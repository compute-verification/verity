"""The mixture-of-experts router: one token row's expert ids and their weights, from the router's logits (and a selection bias).

    ExpertRouter_v1{experts, k, score, renormalize, scale, routine, values_per_thread}
        score "softmax":      (logits: experts bf16) -> (weight: k f32, ids: k i32)
        score "sigmoid_bias": (logits: experts f32, bias: experts f32) -> (weight: k f32, ids: k i32); routine "trtllm": k bf16 weights

``score`` is how an expert is scored: "softmax" (an f32 softmax with values_per_thread values a thread, the weights the
probabilities) or "sigmoid_bias" (the sigmoid, selected by sigmoid + bias, weighted by the sigmoid). ``routine`` is the kernel:
"vllm" (`topk_softmax`), "vllm_warp" (`grouped_topk`'s single-group warp kernel, which recovers the sigmoid as score - bias),
"vllm_block" (its block kernel, which reads the sigmoid back) or "trtllm" (FlashInfer's routing under fast math: MUFU.TANH,
flushed subnormals, keys ordered with -0 below +0 and NaN above +inf). The k slots are the largest keys, value descending, then
lower expert first. ``renormalize`` divides the weights by their sum; ``scale`` then multiplies them (sigmoid_bias only).

The Calls are cut at each MUFU and where a value is read more than once (`ExpertRouterRowShift_v1`, the exponential `NvExpf_v2`,
`ExpertRouterRowNormalize_v1`; per expert `ExpertRouterElement_v1`: `ExpertRouterElementIn_v1`, the MUFUs,
`ExpertRouterElementOut_v1`), then one `ExpertRouterRowSelect_v1` selects the slots and computes their weights. The reference is
`router_reference`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add, and_reduce, const_bits, mux, or_reduce
from verity.circuits.boolean.trace import part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import mufu as MU
from verity.circuits.ops.boolean import softmax as SM
from verity.circuits.refs import array_of, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

__all__ = ["ExpertRouter", "ExpertRouterRowNormalize", "ExpertRouterRowRenormalize", "ExpertRouterElement", "ExpertRouterElementIn", "ExpertRouterElementMid",
           "ExpertRouterElementOut", "ExpertRouterRowShift", "ExpertRouterRowSelect", "ROUTINES", "router_launch"]

BF16 = Array(16, BL.BIT)
F32 = I32 = Array(32, BL.BIT)
FLAGS = Array(4, BL.BIT)

#: the kernels of each score
ROUTINES = {"softmax": ("vllm",), "sigmoid_bias": ("vllm_block", "vllm_warp", "trtllm")}
#: the masked value of a selected expert in `topk_softmax`, -10000.f
MASKED = 0xC61C4000
NEG_INF, F32_NAN_PTX = 0xFF800000, 0x7FFFFFFF
#: `cg::reduce`'s warp butterfly: shfl.bfly lane masks
WARP_BUTTERFLY = (16, 8, 4, 2, 1)


def _bits(x: float) -> int:
    return int(np.float32(x).view(np.uint32))


def traced(name: str, statics: tuple[str, ...], signature, build, doc: str):
    """The Definition ``name_v1`` whose circuit at each binding S is ``build(C, S, *elements)`` traced once."""
    return EW.specialized(name, 1, list(statics), lambda S: lambda C, *e: build(C, S, *e), signature, doc=doc)


def _f32(x: float) -> list:
    return const_bits(_bits(x), 32)


# --- f32 words compared --------------------------------------------------------------------------------------------------------

def _nan(C, w):
    return C.AND(and_reduce(C, w[23:31]), or_reduce(C, w[:23]))


def _order_key(C, w):
    """w's place in f32's order as an unsigned number, +0 and -0 at one place (a NaN's is no place)."""
    neg = C.AND(w[31], or_reduce(C, w[:31]))
    return [b ^ neg for b in w[:31]] + [NOT(neg)]


def _twiddle_key(C, w):
    """``TwiddleIn(w)``: sign ? ~w : w | 2^31, -0 below +0, a NaN with its sign clear above +inf."""
    return [b ^ w[31] for b in w[:31]] + [NOT(w[31])]


def _key_of(bits: int) -> int:
    return ~bits & 0xFFFFFFFF if bits >> 31 and bits & 0x7FFFFFFF else (bits | 0x80000000) & 0xFFFFFFFF


def _less(C, a, b, tie=ZERO):
    """``a < b`` as unsigned numbers, or ``a == b`` and ``tie``: the borrow of ``a - b - tie``."""
    return NOT(add(C, a, [NOT(x) for x in b], cin=NOT(tie), width=len(a), carry_out=True)[-1])


def _eq_word(C, w, c: int):
    return and_reduce(C, [b if (c >> i) & 1 else NOT(b) for i, b in enumerate(w)])


def _plus_zero(C, w):
    """``+0 + w`` but a NaN kept: w with -0 made +0."""
    return list(w[:-1]) + [C.AND(w[-1], or_reduce(C, w[:-1]))]


def _butterfly(C, op, vals: list):
    """Lane 0 after the xor-T/2 .. 1 butterfly over the T lanes ``vals``."""
    T, mask = len(vals), len(vals) // 2
    while mask >= 1:
        vals = [op(C, vals[t], vals[t ^ mask]) for t in range(T)]
        mask //= 2
    return vals[0]


def _lane0_sum(C, z: list, op):
    """Lane 0's `cg::reduce(warp, z, plus)` when lanes [0, len(z)) hold z and the others +0, an add of a +0 lane dropped."""
    memo: dict = {}

    def lane(j: int, t: int):
        if j == 0:
            return z[t] if t < len(z) else None
        if (j, t) not in memo:
            a, b = lane(j - 1, t), lane(j - 1, t ^ WARP_BUTTERFLY[j - 1])
            memo[j, t] = a if b is None else b if a is None else op(C, a, b)
        return memo[j, t]

    return lane(len(WARP_BUTTERFLY), 0)


# --- the softmax's probabilities -----------------------------------------------------------------------------------------------

def _fmaxf(C, a, b):
    """``fmaxf``: the larger by f32's order, +0 over -0; a NaN operand yields the other, two NaNs 0x7FFFFFFF."""
    na, nb = _nan(C, a), _nan(C, b)
    take_a = _less(C, _order_key(C, b), _order_key(C, a))
    zeros = C.AND(NOT(or_reduce(C, a[:31])), NOT(or_reduce(C, b[:31])))
    m = mux(C, take_a, a, b)
    m = m[:31] + [m[31] ^ C.AND(zeros, m[31] ^ C.AND(a[31], b[31]))]
    m = mux(C, nb, a, mux(C, na, b, m))
    return mux(C, C.AND(na, nb), const_bits(F32_NAN_PTX, 32), m)


def _threads(S, vals: list) -> list[list]:
    if S.experts % S.values_per_thread:
        raise ValueError(f"ExpertRouter: experts must be a multiple of values_per_thread (experts={S.experts}, values_per_thread={S.values_per_thread})")
    return [vals[t * S.values_per_thread:(t + 1) * S.values_per_thread] for t in range(S.experts // S.values_per_thread)]


def _shift(C, S, *logits):
    """``f32(logits_i) - max``, the max fmaxf's over each thread's values_per_thread values in order, then the warp butterfly."""
    x = [fp.bf16_to_f32(h) for h in logits]
    tmax = []
    for vs in _threads(S, x):
        m = vs[0]
        for v in vs[1:]:
            m = _fmaxf(C, m, v)
        tmax.append(m)
    rmax = _butterfly(C, _fmaxf, tmax)
    return [fp.f32_sub(C, v, rmax) for v in x]


def _normalize(C, S, *ex):
    """``isfinite(q_i) ? q_i : 0`` for ``q_i = ex_i * (1 / sum)``, the sum in the shift's geometry from +0, ``1 / sum`` div.rn."""
    tsum = []
    for vs in _threads(S, list(ex)):
        s = _plus_zero(C, vs[0])
        for v in vs[1:]:
            s = fp.f32_add(C, s, v)
        tsum.append(s)
    rcp = fp.f32_div(C, _f32(1.0), _butterfly(C, fp.f32_add, tsum))
    out = []
    for v in ex:
        q = fp.f32_mul(C, v, rcp)
        finite = NOT(and_reduce(C, q[23:31]))
        out.append([C.AND(finite, b) for b in q])
    return out


ExpertRouterRowShift = traced("ExpertRouterRowShift", ("experts", "values_per_thread"),
                              lambda S: ((("logits", Array(S.experts, BF16)),), Array(S.experts, F32)), _shift, "topk_softmax's x_i - max: fmaxf in the kernel's geometry, F32 subtraction")
ExpertRouterRowNormalize = traced("ExpertRouterRowNormalize", ("experts", "values_per_thread"),
                                  lambda S: ((("ex", Array(S.experts, F32)),), Array(S.experts, F32)), _normalize, "topk_softmax's probabilities from the exponentials: ex_i * (1 / sum), NaN and Inf 0")


def _renormalize(C, S, *w):
    """``w_k * (1 / d)``, d the sum of the w from +0 in slot order, or 1 where the sum is not above +0."""
    acc = _plus_zero(C, w[0])
    for v in w[1:]:
        acc = fp.f32_add(C, acc, v)
    pos = C.AND(NOT(acc[31]), C.AND(or_reduce(C, acc[:31]), NOT(_nan(C, acc))))
    scale = fp.f32_div(C, _f32(1.0), mux(C, pos, acc, _f32(1.0)))
    return [fp.f32_mul(C, v, scale) for v in w]


ExpertRouterRowRenormalize = traced("ExpertRouterRowRenormalize", ("k",), lambda S: ((("w", Array(S.k, F32)),), Array(S.k, F32)),
                               _renormalize, "topk_softmax's renormalisation: each weight times 1 / (their sum, or 1)")


# --- the sigmoid scores ---------------------------------------------------------------------------------------------------------

#: each sigmoid's routine: "cuda_tanhf" (`0.5f * tanhf(0.5f * x) + 0.5f` by MUFU.EX2, MUFU.RCP and tanhf's polynomial),
#: "mufu_tanh" (the same under fast math: MUFU.TANH, FTZ)
ELEMENT_ROUTINES = {"vllm_block": "cuda_tanhf", "vllm_warp": "cuda_tanhf", "trtllm": "mufu_tanh"}


def _score_in_signature(S):
    if S.routine == "cuda_tanhf":
        return (("x", F32),), Tuple(F32, F32, FLAGS)
    if S.routine == "mufu_tanh":
        return (("x", F32),), F32
    raise ValueError(f"ExpertRouterElementIn: no routine {S.routine!r}")


def _score_in(C, S, x):
    """"mufu_tanh": ``FMUL.FTZ(x, 0.5)``. "cuda_tanhf": everything that reads x or ``h = x * 0.5`` before the MUFUs: the ex2 operand
    ``|h| * 2 log2 e``, tanhf's polynomial ``fma(h, q, h)`` and the flags (big: ``0x3F199999 < |h|``, not NaN; saturated:
    ``0x41102CB3 < |h|``; h's sign; x finite)."""
    if S.routine == "mufu_tanh":
        return SM.f32_mul_ftz_gpu(C, x, _f32(0.5))
    h = fp.f32_mul(C, x, _f32(0.5))
    mag = list(h[:31])
    t_big = C.AND(_less(C, const_bits(0x3F199999, 31), mag), NOT(_less(C, const_bits(0x7F800000, 31), mag)))
    s = fp.f32_mul(C, h, h)
    p = fp.f32_fma(C, s, const_bits(0x3C80F082, 32), const_bits(0xBD563CAE, 32))
    p = fp.f32_fma(C, s, p, const_bits(0x3E085941, 32))
    p = fp.f32_fma(C, s, p, const_bits(0xBEAAA9ED, 32))
    small = fp.f32_fma(C, h, fp.f32_fma(C, s, p, _f32(0.0)), h)
    return [fp.f32_mul(C, mag + [ZERO], const_bits(0x4038AA3B, 32)), small,
            [t_big, _less(C, const_bits(0x41102CB3, 31), mag), h[31], NOT(and_reduce(C, x[23:31]))]]


def _score_mid(C, e):
    return fp.f32_add(C, e, _f32(1.0))


def _score_out_signature(S):
    if S.routine == "cuda_tanhf":
        return (("r", F32), ("small", F32), ("flags", FLAGS), ("b", F32)), Tuple(F32, F32)
    if S.routine == "mufu_tanh":
        return (("t", F32), ("b", F32)), Tuple(F32, F32)
    raise ValueError(f"ExpertRouterElementOut: no routine {S.routine!r}")


def _score_out(C, S, *args):
    """(the sigmoid, the selection score). "cuda_tanhf": ``big = saturated ? 1 : fma(r, -2, 1)`` with h's sign where flagged, else
    the polynomial, then ``fma(t, 0.5, 0.5)``; the score ``b + sig``, +-0 made +0, -inf unless x and b are finite. "mufu_tanh":
    ``FFMA.FTZ(t, 0.5, 0.5)`` and ``FADD.FTZ(sig, b)``."""
    if S.routine == "mufu_tanh":
        t, b = args
        sig = SM.f32_fma_ftz_gpu(C, t, _f32(0.5), _f32(0.5))
        return [sig, SM.f32_add_ftz_gpu(C, sig, b)]
    r, small, flags, b = args
    t_big, sat, neg, x_finite = flags
    one = _f32(1.0)
    big = mux(C, sat, one, fp.f32_fma(C, r, _f32(-2.0), one))
    sig = fp.f32_fma(C, mux(C, t_big, big[:31] + [big[31] ^ neg], small), _f32(0.5), _f32(0.5))
    biased = fp.f32_add(C, b, sig, ir_nan=True)
    nonzero = or_reduce(C, biased[:31])
    finite = C.AND(x_finite, NOT(and_reduce(C, b[23:31])))
    return [sig, mux(C, finite, [C.AND(nonzero, v) for v in biased], const_bits(NEG_INF, 32))]


ExpertRouterElementIn = part("ExpertRouterElementIn", ("routine",), _score_in_signature, _score_in,
                           "The sigmoid before its MUFUs: the ex2 operand, tanhf's polynomial and the flags")
ExpertRouterElementMid = part("ExpertRouterElementMid", (), lambda S: ((("e", F32),), F32), lambda C, S, e: _score_mid(C, e),
                            "The sigmoid between its MUFUs: e + 1")
ExpertRouterElementOut = part("ExpertRouterElementOut", ("routine",), _score_out_signature, _score_out,
                            "The sigmoid after its last MUFU, and the selection score")


# --- the slots and their weights ------------------------------------------------------------------------------------------------

def _argmax(C, E: int, nb: int, keys, ok=None):
    """The first strict maximum's index, entry j taking part where ``ok[j]``."""
    best, idx = keys[0], [ZERO] * nb
    for j in range(1, E):
        gt = _less(C, best, keys[j]) if ok is None else C.AND(ok[j], _less(C, best, keys[j]))
        best, idx = mux(C, gt, keys[j], best), mux(C, gt, const_bits(j, nb), idx)
    return idx


def _pick(C, rows: list, idx):
    """``rows[idx]``, rows[0] past the end."""
    level = list(rows) + [rows[0]] * ((1 << len(idx)) - len(rows))
    for bit in idx:
        level = [mux(C, bit, level[i + 1], level[i]) for i in range(0, len(level), 2)]
    return level[0]


def _id_word(i, nb: int):
    return list(i) + [ZERO] * (32 - nb)


def _softmax_topk(C, S, *p):
    """k rounds on the probabilities p: round 0 the first strict maximum, round k the first maximum among the experts after
    round k-1's (p, id) in the kernel's order (the others masked to -10000.f), each weight p[id]."""
    E, nb = S.experts, max(1, (S.experts - 1).bit_length())
    masked = const_bits(_key_of(MASKED), 32)
    nan = [_nan(C, v) for v in p]
    key = [_order_key(C, v) for v in p]
    ok = [NOT(n) for n in nan]
    ids = [_argmax(C, E, nb, [[OR(C, nan[0], b) for b in key[0]]] + key[1:], ok)]
    sel = [_pick(C, list(p), ids[0])]
    for _ in range(1, S.k):
        w, e = sel[-1], ids[-1]
        kw, okw = _order_key(C, w), NOT(_nan(C, w))
        q = [mux(C, C.AND(C.AND(okw, ok[i]), _less(C, key[i], kw, _less(C, e, const_bits(i, nb)))), key[i], masked)
             for i in range(E)]
        ids.append(_argmax(C, E, nb, q, [ONE] * E))
        sel.append(_pick(C, list(p), ids[-1]))
    return sel + [_id_word(i, nb) for i in ids]


def _slots(C, E: int, T: int, nb: int, s, v, key_of):
    """The k slots by the keys of s, each with (s, v) of its expert: slot k the first maximum among the experts after slot
    k-1's (key, id), the others' keys 0."""
    key = [key_of(C, w) for w in s]
    rows = [list(a) + list(b) for a, b in zip(s, v)]
    ids = [_argmax(C, E, nb, key)]
    picked = [_pick(C, rows, ids[0])]
    for _ in range(1, T):
        kw, e = key_of(C, picked[-1][:32]), ids[-1]
        ids.append(_argmax(C, E, nb, [[C.AND(_less(C, key[i], kw, _less(C, e, const_bits(i, nb))), b) for b in key[i]]
                                      for i in range(E)]))
        picked.append(_pick(C, rows, ids[-1]))
    return ids, [(r[:32], r[32:]) for r in picked]


def _sigmoid_topk(C, S, *sv):
    """`grouped_topk`'s slots and `write_outputs` on the selection scores s and the second values v (the sigmoids, "vllm_block"; the
    biases, "vllm_warp", the sigmoid then s - v): ``z_k`` the slot's sigmoid where its score is not -inf, else 0, then
    ``z_k * (scale / (sum + 1e-20))`` (+0 for a slot at -inf), or 1 / k in every slot when none is finite."""
    E, T, nb = S.experts, S.k, max(1, (S.experts - 1).bit_length())
    ids, picked = _slots(C, E, T, nb, sv[:E], sv[E:], _order_key)
    fin = [NOT(_eq_word(C, w, NEG_INF)) for w, _ in picked]
    u = [list(vk) if S.routine == "vllm_block" else fp.f32_sub(C, w, vk) for w, vk in picked]
    z = [[C.AND(fin[k], b) for b in u[k]] for k in range(T)]
    add_ = lambda C_, a, b: fp.f32_add(C_, a, b, ir_nan=True)  # noqa: E731
    total = fp.f32_add(C, _lane0_sum(C, z, add_), _f32(1e-20), ir_nan=True)
    q = fp.f32_div(C, _f32(S.scale), total, ir_nan=True)
    any_fin = or_reduce(C, fin)
    even = const_bits(int((np.float32(1.0) / np.float32(T)).view(np.uint32)), 32)
    out = [mux(C, any_fin, [C.AND(fin[k], b) for b in fp.f32_mul(C, z[k], q, ir_nan=True)], even) for k in range(T)]
    return out + [_id_word(i, nb) for i in ids]


def _trtllm_topk(C, S, *sk):
    """FlashInfer's routing from the sigmoids and the keys: the slots by ``TwiddleIn(key)``, then ``bf16((sig_k * scale) *
    rcp(sum + 1e-20))``, the sum the warp butterfly of the slots' sigmoids (FADD.FTZ), MUFU.RCP."""
    E, T, nb = S.experts, S.k, max(1, (S.experts - 1).bit_length())
    ids, picked = _slots(C, E, T, nb, sk[E:], sk[:E], _twiddle_key)
    sig = [vk for _, vk in picked]
    r = MU.mufu_rcp(C, SM.f32_add_ftz_gpu(C, _lane0_sum(C, sig, SM.f32_add_ftz_gpu), _f32(1e-20)))
    out = [fp.f32_to_bf16(C, SM.f32_mul_ftz_gpu(C, SM.f32_mul_ftz_gpu(C, w, _f32(S.scale)), r), 0x7FFF) for w in sig]
    return out + [_id_word(i, nb) for i in ids]


def _topk_signature(S):
    if S.score == "softmax":
        return (("p", Array(S.experts, F32)),), Tuple(Array(S.k, F32), Array(S.k, I32))
    if S.routine == "trtllm":
        return (("sig", Array(S.experts, F32)), ("key", Array(S.experts, F32))), Tuple(Array(S.k, BF16), Array(S.k, I32))
    return (("s", Array(S.experts, F32)), ("v", Array(S.experts, F32))), Tuple(Array(S.k, F32), Array(S.k, I32))


def _topk(C, S, *args):
    if S.score == "softmax":
        return _softmax_topk(C, S, *args)
    return (_trtllm_topk if S.routine == "trtllm" else _sigmoid_topk)(C, S, *args)


ExpertRouterRowSelect = traced("ExpertRouterRowSelect", ("experts", "k", "score", "scale", "routine"), _topk_signature, _topk,
                        "The k slots in key order and their weights (softmax: the probabilities; sigmoid_bias: write_outputs)")


# --- the operation ---------------------------------------------------------------------------------------------------------------

def _check(S) -> None:
    if S.score not in ROUTINES or S.routine not in ROUTINES[S.score]:
        raise ValueError(f"ExpertRouter: no routine {S.routine!r} of score {S.score!r} (routines: {ROUTINES})")
    if not 1 <= S.k <= min(S.experts, 32):
        raise ValueError(f"ExpertRouter: k must be in [1, min(experts, 32)] (experts={S.experts}, k={S.k})")
    if S.score == "softmax":
        if S.scale is not None or not S.values_per_thread or S.experts % S.values_per_thread or (S.experts // S.values_per_thread) & (S.experts // S.values_per_thread - 1):
            raise ValueError(f"ExpertRouter: softmax takes no scale and values_per_thread dividing experts into a power of two of threads "
                             f"(experts={S.experts}, values_per_thread={S.values_per_thread}, scale={S.scale})")
    elif S.values_per_thread is not None or not S.renormalize or S.scale is None:
        raise ValueError("ExpertRouter: sigmoid_bias renormalises (renormalize=True), takes a scale and no values_per_thread")


def _signature(S):
    _check(S)
    if S.score == "softmax":
        return (("logits", Array(S.experts, BF16)),), Tuple(Array(S.k, F32), Array(S.k, I32))
    w = BF16 if S.routine == "trtllm" else F32
    return (("logits", Array(S.experts, F32)), ("bias", Array(S.experts, F32))), Tuple(Array(S.k, w), Array(S.k, I32))


def _score(B, S, x, b):
    """One expert's (sigmoid, selection score): "cuda_tanhf", `ExpertRouterElementIn_v1`, MUFU.EX2, `ExpertRouterElementMid_v1`,
    MUFU.RCP, `ExpertRouterElementOut_v1`; "mufu_tanh", `ExpertRouterElementIn_v1`, MUFU.TANH, `ExpertRouterElementOut_v1`."""
    a_in, a_out = bind(ExpertRouterElementIn, routine=S.routine), bind(ExpertRouterElementOut, routine=S.routine)
    if S.routine == "mufu_tanh":
        return B.call(a_out, B.call(MU.MufuTanh, B.call(a_in, x)), b)
    a = B.call(a_in, x)
    return B.call(a_out, B.call(MU.MufuRcpFtz, B.call(ExpertRouterElementMid, B.call(MU.MufuEx2Ftz, a[0]))), a[1], a[2], b)


def _score_signature(S):
    if S.routine not in ("cuda_tanhf", "mufu_tanh"):
        raise ValueError(f"ExpertRouterElement: no routine {S.routine!r}")
    return (("x", F32), ("b", F32)), Tuple(F32, F32)


ExpertRouterElement = CompositeDefinition("ExpertRouterElement", 1, ("routine",), _score_signature, _score, doc=_score.__doc__,
                                          conformance="exact-model-tested")


def _body(B, S, logits, bias=None):
    """softmax: `ExpertRouterRowShift_v1`, `NvExpf_v2` on each expert, `ExpertRouterRowNormalize_v1`, `ExpertRouterRowSelect_v1`,
    under renormalize `ExpertRouterRowRenormalize_v1`; sigmoid_bias: `ExpertRouterElement_v1` on each expert, then
    `ExpertRouterRowSelect_v1`."""
    topk = bind(ExpertRouterRowSelect, experts=S.experts, k=S.k, score=S.score, scale=S.scale, routine=S.routine)
    if S.score == "softmax":
        d = B.call(bind(ExpertRouterRowShift, experts=S.experts, values_per_thread=S.values_per_thread), logits)
        p = B.call(bind(ExpertRouterRowNormalize, experts=S.experts, values_per_thread=S.values_per_thread), B.batch(_nv_expf(), d, axes=(0,)))
        r = B.call(topk, p)
        if not S.renormalize:
            return r
        return tuple_of(B.call(bind(ExpertRouterRowRenormalize, k=S.k), r[0]), r[1])
    sc = B.batch(bind(ExpertRouterElement, routine=ELEMENT_ROUTINES[S.routine]), logits, bias, axes=(0, 0))
    sig, s = array_of([sc[e][0] for e in range(S.experts)]), array_of([sc[e][1] for e in range(S.experts)])
    if S.routine == "trtllm":
        return B.call(topk, sig, s)
    return B.call(topk, s, sig if S.routine == "vllm_block" else bias)


def _nv_expf():
    """CUDA's `expf` on bits, the exponential's Definition."""
    from operations.math import libdevice

    return bind(libdevice.ExpF32, routine="cuda_expf")


ExpertRouter = CompositeDefinition("ExpertRouter", 1, ("experts", "k", "score", "renormalize", "scale", "routine",
                                                     "values_per_thread"), _signature, _body, doc=_body.__doc__, conformance="exact-model-tested")


# --- the launch rule ------------------------------------------------------------------------------------------------------------

def router_launch(op: str, experts: int, tokens: int, topk: int, renormalize: bool, scale: float | None = None) -> dict:
    """`ExpertRouter_v1`'s statics for one launch of ``op``: "topk_softmax" (`_moe_C.topk_softmax`), "grouped_topk"
    (`_moe_C.grouped_topk`, one group, sigmoid, fused) or "trtllm_routing" (FlashInfer's routing, one group, sigmoid). Refuses
    (ValueError) a launch no binding computes: topk_softmax past 512 experts or off a power of two, grouped_topk without
    renormalising or where its tuned top-16 tiers could run."""
    if op == "topk_softmax":
        if experts & (experts - 1) or experts > 512:
            raise ValueError(f"router_launch: topk_softmax over {experts} experts takes another kernel")
        per = min(16, 2 * experts) // 2
        return dict(experts=experts, k=topk, score="softmax", renormalize=renormalize, scale=None, routine="vllm",
                    values_per_thread=max(1, experts // (per * 32)) * per)
    if op == "grouped_topk":
        if not renormalize or (topk > 8 and 512 < experts < 1024):
            raise ValueError(f"router_launch: grouped_topk at renormalize={renormalize}, {experts} experts, top {topk}")
        routine = "vllm_block" if experts >= 1024 or (experts >= 256 and tokens <= 1024) else "vllm_warp"
        return dict(experts=experts, k=topk, score="sigmoid_bias", renormalize=True, scale=float(scale), routine=routine,
                    values_per_thread=None)
    if op == "trtllm_routing":
        if not renormalize:
            raise ValueError("router_launch: FlashInfer's sigmoid routing renormalises")
        return dict(experts=experts, k=topk, score="sigmoid_bias", renormalize=True, scale=float(scale), routine="trtllm",
                    values_per_thread=None)
    raise ValueError(f"router_launch: no router {op!r}")
