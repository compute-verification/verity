"""Greedy sampling as ATen's `argmax` computes it on a row with a NaN: `TokenSelectNanFirst_v1{V}`, the lowest index of a NaN when
the row holds one, else the lowest index of the maximum, +0 and -0 equal, index 0 for a row of -inf.  `TokenSelect_v1` never
takes a NaN (index 0 when logits[0] is one); the two agree on every row without a NaN.

* `Bf16IsNan_v1`: a bf16 NaN, from two strict comparisons: a word is a NaN iff it is neither below +inf nor above -inf.
* `TokenSelectNanFirstChunkStep_v1`: (best, index, i, NaN seen) takes (x, i) iff no NaN is seen and x is a NaN or above best.
* `TokenSelectNanFirstChunk_v1{C}`: that scan over a chunk of C logits from (-inf, 0, 0, 0), its last lane's test alone:
  (best, its index in the chunk, whether the chunk holds a NaN).
* `TokenSelectNanFirstCombine_v1{V,C}`: from (logits[0], 0), chunk c's partial is taken iff no NaN is held yet and the partial
  is a NaN or above the running best.
* `TokenSelectNanFirst_v1{V}`: the row's V-chunks of `dead_free.CHUNK` logits, each by the chunk Definition, then the combine.
"""
from __future__ import annotations

from verity.circuits.defs import bind, composite
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import BIT, BitAnd, BitNot, BitOr, SelectI32
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

from verity_vllm.definitions.evidence import entry
from verity_vllm.program.frontend.gemm_targets import REGISTERED
from verity_vllm.definitions.registry import prims as P
from verity_vllm.definitions.registry.b1 import NEG_INF_BF16, chunks
from verity_vllm.definitions.registry.dead_free import CHUNK
from verity_vllm.definitions.registry.prims import BF16, I32

POS_INF_BF16 = 0x7F80
_CONF = ("exact-model-tested; cc 10.3, 148 SMs (torch 2.13): property glm53_v1_token_path_capture in run {run_record}, torch.argmax "
         "over f32 and bf16 rows of 154,880 logits (ties at chunk and shard boundaries, signed zeros, infinities, subnormals, NaNs) at "
         "batch sizes 1 to 384 equal to the rule this Definition computes on all 6,146 rows; the Definition is held to the rule on "
         "CPU").format(run_record=entry("glm53_v1_token_path_capture", REGISTERED["blackwell_ultra"])["run_record"])


@composite("Bf16IsNan", 1, [], lambda S: ((("x", BF16),), BIT), conformance="exact-model-tested")
def Bf16IsNan(B, S, x):
    """1 iff ``x`` is a bf16 NaN: `Bf16GtStrict` is false against a NaN on either side, and true for every other word against
    one of the infinities."""
    below_inf = B.call(P.Bf16GtStrict, B.call(const(16, POS_INF_BF16)), x)
    above_neg_inf = B.call(P.Bf16GtStrict, x, B.call(const(16, NEG_INF_BF16)))
    return B.call(BitNot, B.call(BitOr, below_inf, above_neg_inf))


def _take(B, x, best, seen):
    """(take x, x is a NaN): x replaces best iff no NaN is held and x is a NaN or strictly above best."""
    nan = B.call(Bf16IsNan, x)
    return B.call(BitAnd, B.call(BitNot, seen), B.call(BitOr, nan, B.call(P.Bf16GtStrict, x, best))), nan


@composite("TokenSelectNanFirstChunkStep", 1, [],
           lambda S: ((("carry", Tuple(BF16, I32, I32, BIT)), ("x", BF16)), Tuple(Tuple(BF16, I32, I32, BIT), I32)),
           conformance="model-untested")
def TokenSelectNanFirstChunkStep(B, S, carry, x):
    """(best, index, i, NaN seen) to (x, i, i + 1, 1) when x is taken (`_take`), else (best, index, i + 1, seen OR x is a NaN);
    each select's else branch is x and i, as `b1.TokenSelectChunkStep_v1`'s, so C steps lower flat."""
    best, best_i, i, seen = carry[0], carry[1], carry[2], carry[3]
    take, nan = _take(B, x, best, seen)
    keep = B.call(BitNot, take)
    ni = B.call(SelectI32, keep, best_i, i)
    nxt = tuple_of(B.call(P.SelectBf16, keep, best, x), ni, B.call(P.I32Add, i, B.call(const(32, 1))), B.call(BitOr, seen, nan))
    return tuple_of(nxt, ni)


@composite("TokenSelectNanFirstChunk", 1, ["C"], lambda S: ((("x", Array(S.C, BF16)),), Tuple(BF16, I32, BIT)),
           conformance="model-untested")
def TokenSelectNanFirstChunk(B, S, x):
    """A chunk's partial: (its first NaN, that index, 1) when it holds a NaN, else (its first maximum above -inf, that index, 0),
    and (-inf, 0, 0) for a chunk of -inf."""
    zero = B.call(const(32, 0))
    init = tuple_of(B.call(const(16, NEG_INF_BF16)), zero, zero, B.call(const(1, 0)))
    c = B.scan(TokenSelectNanFirstChunkStep, init, xs=(x[0:S.C - 1],))[0] if S.C > 1 else init
    take, nan = _take(B, x[S.C - 1], c[0], c[3])
    keep = B.call(BitNot, take)
    return tuple_of(B.call(P.SelectBf16, keep, c[0], x[S.C - 1]), B.call(SelectI32, keep, c[1], c[2]), B.call(BitOr, c[3], nan))


def _combine_type(S):
    n = len(chunks(S.V, S.C))
    return (("x0", BF16), ("best", Array(n, BF16)), ("idx", Array(n, I32)), ("nan", Array(n, BIT))), I32


@composite("TokenSelectNanFirstCombine", 1, ["V", "C"], _combine_type, conformance="model-untested")
def TokenSelectNanFirstCombine(B, S, x0, best, idx, nan):
    """`TokenSelectNanFirst_v1{V}` from logits[0] and its V-chunks' partials: from (x0, 0, x0 is a NaN), chunk c's (best[c],
    cC + idx[c]) is taken iff no NaN is held and nan[c] or best[c] is above the running best, the running best after chunks
    0 .. c-1 being at least each number in them, so a chunk's first maximum or first NaN is the row's."""
    n = len(chunks(S.V, S.C))
    run, run_i, seen = x0, B.call(const(32, 0)), B.call(Bf16IsNan, x0)
    for c in range(n):
        take = B.call(BitAnd, B.call(BitNot, seen), B.call(BitOr, nan[c], B.call(P.Bf16GtStrict, best[c], run)))
        keep = B.call(BitNot, take)
        at = idx[c] if c == 0 else B.call(P.I32Add, idx[c], B.call(const(32, c * S.C)))
        run_i = B.call(SelectI32, keep, run_i, at)
        if c < n - 1:
            run = B.call(P.SelectBf16, keep, run, best[c])
            seen = B.call(BitOr, seen, nan[c])
    return run_i


@composite("TokenSelectNanFirst", 1, ["V"], lambda S: ((("logits", Array(S.V, BF16)),), I32), conformance=_CONF)
def TokenSelectNanFirst(B, S, logits):
    """ATen `argmax` over the bf16 logits (or their exact f32 widening): the lowest index of a NaN if any, else the lowest index of
    the maximum, +0 = -0; order-free, so the same index from any reduction tree."""
    if S.V == 1:
        return B.call(const(32, 0))
    C = min(CHUNK, S.V)
    parts = [B.call(bind(TokenSelectNanFirstChunk, C=hi - lo), logits[lo:hi]) for lo, hi in chunks(S.V, C)]
    n = len(parts)
    best = Coll(Array(n, BF16), concat([p[0].refs for p in parts]))
    idx = Coll(Array(n, I32), concat([p[1].refs for p in parts]))
    nan = Coll(Array(n, BIT), concat([p[2].refs for p in parts]))
    return B.call(bind(TokenSelectNanFirstCombine, V=S.V, C=C), logits[0], best, idx, nan)
