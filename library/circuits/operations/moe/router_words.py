"""vLLM's `topk_softmax` router on words: one token row's top-k experts and their probabilities.

    NvExpf_v1                          (x: f32) -> f32     CUDA's `expf` as its instructions compute it
    ArgmaxStepF32_v1                   ((best, best_index, i), x) -> ((best', best_index', i + 1), best_index')
    MoeRouterTopK_v1{E, TOPK, VPT}     (logits: E bf16) -> (TOPK f32 weights, TOPK i32 ids)
    MoeRouterTopKNorm_v1{E, TOPK, VPT} the same ids, the weights divided by their sum

The softmax is the kernel's: E / VPT threads of VPT values each take their maximum and their sum of exponentials in column
order, a warp's xor butterfly joins the threads, and ``p_i = expf(x_i - max) * (1 / sum)``, a probability that is not finite
0. TOPK rounds then each take the first maximum (a strict compare in index order) and mask it to -10000. The normalized
weights are each times ``1 / sum``, the selected probabilities added in slot order from +0 and a sum not above 0 taken as 1.
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import F32Add, F32Div, F32Fma, F32Max, F32Mul, f32_of
from verity.circuits.ops.mufu import MufuEx2Ftz
from verity.circuits.ops.prims import ZERO32, Bf16ToF32, const
from verity.circuits.ops.scalar import F32BitsShl23, F32IsFinite, F32Neg, F32Sat, I32Add, I32Eq, SelectF32, SelectI32
from verity.circuits.refs import Coll, array_of, tuple_of
from verity.circuits.types import Array, Tuple

from operations.math.primitives import F32FmaRm, F32GtStrict, F32Sub
from operations.math.words import BF16, F32, I32, f32c
from operations.unregistered import composite

__all__ = ["ArgmaxStepF32", "MoeRouterTopK", "MoeRouterTopKNorm", "NvExpf"]

_CARRY = Tuple(F32, I32, I32)


@composite("NvExpf", 1, [], lambda S: ((("x", F32),), F32), conformance="exact-model-tested")
def NvExpf(B, S, x):
    """``j = floor(x log2(e))`` saturated, by a round-down FMA against a magic constant whose sum's low bits are j's biased
    exponent; ``f = x log2(e) - j`` in two FMAs over log2(e)'s high and low parts; then ``ex2(f) 2^j``."""
    t = B.call(F32Fma, x, B.call(f32c(f32_of(0x3BBB989D))), B.call(f32c(0.5)))
    biased = B.call(F32FmaRm, B.call(F32Sat, t), B.call(f32c(252.0)), B.call(f32c(12582913.0)))
    j = B.call(F32Add, biased, B.call(f32c(-12583039.0)))
    f = B.call(F32Fma, x, B.call(f32c(f32_of(0x3FB8AA3B))), B.call(F32Neg, j))
    f = B.call(F32Fma, x, B.call(f32c(f32_of(0x32A57060))), f)
    return B.call(F32Mul, B.call(MufuEx2Ftz, f), B.call(F32BitsShl23, biased))


@composite("ArgmaxStepF32", 1, [], lambda S: ((("carry", _CARRY), ("x", F32)), Tuple(_CARRY, I32)), conformance="reference-defined")
def ArgmaxStepF32(B, S, carry, x):
    best, best_index, i = carry[0], carry[1], carry[2]
    greater = B.call(F32GtStrict, x, best)
    value = B.call(SelectF32, greater, x, best)
    index = B.call(SelectI32, greater, i, best_index)
    return tuple_of(tuple_of(value, index, B.call(I32Add, i, B.call(const(32, 1)))), index)


def _butterfly(B, op, lanes: list[Coll]) -> Coll:
    """Lane 0 after the rounds ``v[t] = op(v[t], v[t ^ mask])``, mask from half the lanes down to 1."""
    mask = len(lanes) // 2
    while mask:
        lanes = [B.call(op, v, lanes[t ^ mask]) for t, v in enumerate(lanes)]
        mask //= 2
    return lanes[0]


def _probabilities(B, S, logits) -> list[Coll]:
    E, VPT = S.E, S.VPT
    if E % VPT:
        raise ValueError("E must be a multiple of VPT")
    threads = range(E // VPT)
    x = [B.call(Bf16ToF32, logits[i]) for i in range(E)]
    maxima = []
    for t in threads:
        m = x[t * VPT]
        for j in range(1, VPT):
            m = B.call(F32Max, m, x[t * VPT + j])
        maxima.append(m)
    row_max = _butterfly(B, F32Max, maxima)
    exps = [B.call(NvExpf, B.call(F32Sub, v, row_max)) for v in x]
    sums = []
    for t in threads:
        s = B.call(ZERO32)
        for j in range(VPT):
            s = B.call(F32Add, s, exps[t * VPT + j])
        sums.append(s)
    row_sum = _butterfly(B, F32Add, sums)
    reciprocal = B.call(F32Div, B.call(f32c(1.0)), row_sum)
    zero = B.call(ZERO32)
    out = []
    for e in exps:
        q = B.call(F32Mul, e, reciprocal)
        out.append(B.call(SelectF32, B.call(F32IsFinite, q), q, zero))
    return out


def _signature(S):
    return (("logits", Array(S.E, BF16)),), Tuple(Array(S.TOPK, F32), Array(S.TOPK, I32))


@composite("MoeRouterTopK", 1, ["E", "TOPK", "VPT"], _signature)
def MoeRouterTopK(B, S, logits):
    p = _probabilities(B, S, logits)
    masked = B.call(f32c(-10000.0))
    index = [B.call(const(32, i)) for i in range(S.E)]
    weights, ids = [], []
    for _ in range(S.TOPK):
        best = B.scan(ArgmaxStepF32, tuple_of(p[0], index[0], index[1]), xs=(array_of(p[1:]),))[0]
        weights.append(best[0])
        ids.append(best[1])
        p = [B.call(SelectF32, B.call(I32Eq, index[i], best[1]), masked, p[i]) for i in range(S.E)]
    return tuple_of(array_of(weights), array_of(ids))


@composite("MoeRouterTopKNorm", 1, ["E", "TOPK", "VPT"], _signature)
def MoeRouterTopKNorm(B, S, logits):
    selected = B.call(bind(MoeRouterTopK, E=S.E, TOPK=S.TOPK, VPT=S.VPT), logits)
    weights, ids = selected[0], selected[1]
    total = B.call(ZERO32)
    for k in range(S.TOPK):
        total = B.call(F32Add, total, weights[k])
    one = B.call(f32c(1.0))
    scale = B.call(F32Div, one, B.call(SelectF32, B.call(F32GtStrict, total, B.call(ZERO32)), total, one))
    return tuple_of(array_of([B.call(F32Mul, weights[k], scale) for k in range(S.TOPK)]), ids)
