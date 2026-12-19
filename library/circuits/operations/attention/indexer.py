"""The sparse-attention indexer and the two rows written beside it: the indexer's key row and query heads, quantised to e4m3
under a power-of-two scale, the logits of one query token over its keys, and the latent cache row.

    IndexerKey_v1{width, rope_width, epsilon}
        (key: width bf16, weight, bias: width f32, rotary: rope_width bf16) -> (width e4m3, f32)
    IndexerQueryHead_v1{width, rope_width, heads, routine}
        (query: width bf16, rotary: rope_width bf16, weight: bf16) -> (width e4m3, f32)
    IndexerQuery_v1{heads, width, rope_width, routine}      a token's heads of it
    IndexerLogitsElement_v1{heads, width, routine}
        (query: heads x width e4m3, weights: heads f32, key: width e4m3, scale: f32) -> f32
    IndexerLogits_v1{keys, heads, width, routine}         the same over keys keys and their scales
    LatentCacheRow_v1{latent_width, rope_width, epsilon, format, group_size}
        (kv: latent_width + rope_width bf16, weight: latent_width bf16, rotary: rope_width bf16[, scale: f32]) -> rows
    LatentCacheNorm_v1{width, epsilon}    (x, weight: width bf16) -> width bf16      the latent row's RMSNorm
    LatentCacheScale_v1{width, epsilon}   (x: width bf16) -> f32                     its scale, as Calls
    LatentCacheScaleTraced_v1{width, epsilon}                                        its scale, one traced circuit

``rotary`` is the token's rotary cache row, [cos | sin] bf16, each half rope_width / 2; every rotation but the latent row's
is the interleaved one (`rotate`). The query's ``routine`` is "triton" (the ue8m0 scale of `IndexerQuantize_v1`, the quotient
rounded) or "cute_dsl" (the scale from amax's exponent bits, the value times its inverse). The logits' ``routine`` is DeepGEMM's
"deepgemm_wgmma" (each lane's first two heads contracted) or "deepgemm_tcgen05" (four lanes of twice the ReLU). ``format`` is
the latent cache's: "bf16" ([norm | rope] bf16), "e4m3" (every value over the layer's scale) or "e4m3_tiles" (the norm's
values over a scale per ``group_size`` values, then the rope as bf16); ``group_size`` is None but for "e4m3_tiles". The key, the
"triton" query and the "deepgemm_wgmma" logit are each one traced circuit (`_definition`), constants folded and every shared
value computed once; the rest are Calls. `launch` binds the statics from a launch; `indexer_reference` is the reference.
"""
from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np

from verity.circuits import boolean as BL
from verity.circuits.boolean.trace import emit, trace
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import bits as BS
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import cast as BC
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.math import float as MF
from operations.math import int as MI
from operations.norm.rmsnorm import RmsNormRegisterSquareAccumulate, RmsNormRegisterSquares
from operations.position.rope import RotaryEmbeddingHead
from operations.quant.quantize import QuantizeGroup, _log2_ceil_scale
from operations.replay import own_gates, replay, replayed

__all__ = ["IndexerKey", "IndexerLogits", "IndexerLogitsElement", "IndexerLogitsKey", "IndexerLogitsShared", "IndexerQuery",
           "IndexerQuantize", "IndexerQuantizeScale", "IndexerQueryHead", "LatentCacheNorm", "LatentCacheRow", "LatentCacheScale", "LatentCacheScaleEnd",
           "LatentCacheScaleTraced", "launch"]

BIT = BL.BIT
BF16, F32, E4M3 = Array(16, BIT), Array(32, BIT), Array(8, BIT)
TRITON, CUTE_DSL, WGMMA, TCGEN05 = "triton", "cute_dsl", "deepgemm_wgmma", "deepgemm_tcgen05"
QUERY_ROUTINES = (TRITON, CUTE_DSL)
LOGIT_ROUTINES = (WGMMA, TCGEN05)
FORMATS = ("bf16", "e4m3", "e4m3_tiles")
#: a warp's lanes; the fused norm kernel's threads
WARP, THREADS = 32, 128
_CONF = "exact-model-tested"

#: f32(1e-4); f32(1/448), the nearest f32; amax's exponent carry and mask; 2^254 / 2^e's exponent field
F_1EM4, F_INV448, MANT, EXP, INV_EXP = 0x38D1B717, 0x3B124925, 0x007FFFFF, 0x7F800000, 0x7F000000
F_HALF = 0x3F000000


def f32_bits(v: float) -> int:
    return int(np.float32(v).view(np.uint32))


# --- the steps a body takes -------------------------------------------------------------------------------------------------

STEPS = dict(cvt=BC.Bf16ToF32, add=EW.F32Add, mul=EW.F32Mul, fma=EW.F32Fma, div=EW.F32Div, rcp=BM.DivFullRcp,
             scale_a=BM.DivFullScaleA, rsqrt=BM.RsqrtApprox, fabs=SC.F32Fabs, fmaxf=SC.F32Fmaxf, e4m3=SC.F32ToE4m3Sat,
             iadd=EW.I32Add, neg=SC.F32Neg, bf16=BG.F2fpBf16, fma_ftz=BA.F32FmaFtz, ex2=BM.MufuEx2Ftz,
             iand=bind(MI.BitwiseAnd, width=32), isub=bind(MI.IntegerSubtract, width=32), i2f=bind(MI.SignedToF32, width=32),
             ceil=bind(MF.CeilF32, flush_to_zero=True))


class Ops:
    """``o.<step>(*colls)`` a Call of that step's Boolean Definition; ``o.word(bits)`` a 32-bit constant, one Call per word."""

    def __init__(self, B, dot=BG.HopperE4m3QgmmaDot32):
        self.B, self._steps, self._words = B, {**STEPS, "dot": dot}, {}

    def word(self, bits: int) -> Coll:
        if bits not in self._words:
            self._words[bits] = self.B.call(boolean_version(const(32, bits)))
        return self._words[bits]

    def __getattr__(self, name: str):
        d = self._steps[name]
        return lambda *a: self.B.call(d, *a)


def halving_tree(vals: list, op) -> Any:
    """``op`` over a power-of-two count as a lane-0 xor-butterfly takes it: slot t < h becomes op(v[t], v[t + h])."""
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def _row(n: int, words: list, t=F32) -> Coll:
    return Coll(Array(n, t), concat([w.refs for w in words]))


def _latent_rope(width: int):
    """The latent row's rotation of its rope words, the interleaved pairing of vLLM's kernel."""
    return bind(RotaryEmbeddingHead, width=width, pairing="interleaved", routine="vllm", norm=None)


def rotate(o: Ops, x: list, rotary, R: int) -> list:
    """The interleaved rotation of the first R of the f32 words x: element i of pair i // 2 becomes
    fma(x[i], cos, mul(+-x[i ^ 1], sin)), the partner negated for even i; the rest pass."""
    half = R // 2
    cos = [o.cvt(rotary[j]) for j in range(half)]
    sin = [o.cvt(rotary[half + j]) for j in range(half)]
    out = list(x)
    for i in range(R):
        partner = o.neg(x[i ^ 1]) if i % 2 == 0 else x[i ^ 1]
        out[i] = o.fma(x[i], cos[i // 2], o.mul(partner, sin[i // 2]))
    return out


# --- one traced circuit per binding ------------------------------------------------------------------------------------------

def _gates(inner: CompositeDefinition, S, ret) -> Callable:
    """``inner`` at S compiled, as a gate builder over its parameters' leaves, returning ``ret``'s elements."""
    c = BS.compile(bind(inner, **{k: getattr(S, k) for k in inner.statics}))
    widths = BL.elements(ret)

    def run(C, *elements):
        out, at = replay(c, C, [f for e in elements for f in e]), 0
        parts = []
        for w in widths:
            parts.append(out[at:at + w])
            at += w
        return parts
    return run


def _definition(name: str, statics: tuple[str, ...], signature: Callable, body: Callable, traced: Callable[[Any], bool],
                doc: str) -> CompositeDefinition:
    """``name_v1{statics}``: where ``traced(S)``, ``body`` compiled and traced as one circuit (constants folded, a value its
    Calls share computed once); elsewhere ``body``'s Calls."""
    inner = CompositeDefinition(name, 1, statics, signature, body, doc=doc, conformance=_CONF, register=False)
    made: dict[tuple, Any] = {}

    def types(S):
        params, ret = signature(S)
        return [t for _, t in params], ret

    def run(B, S, *c):
        if not traced(S):
            return body(B, S, *c)
        key = tuple(getattr(S, k) for k in statics)
        if key not in made:
            made[key] = trace(_gates(inner, S, types(S)[1]), *types(S))
        return emit(made[key], *types(S), B, *c)

    d = CompositeDefinition(name, 1, statics, signature, run, doc=doc, conformance=_CONF)
    d.inner = inner  # type: ignore[attr-defined]
    return d



def _specialized(name: str, statics: tuple[str, ...], signature: Callable, body: Callable) -> CompositeDefinition:
    """``name_v1{statics}``: ``body``'s Calls compiled and replayed as one circuit per binding."""
    inner = CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__, conformance=_CONF, register=False)
    return EW.specialized(name, 1, statics, replayed(inner, statics, signature), signature, doc=body.__doc__)


def _quantize_scale(B, S, amax):
    """The ue8m0 scale of a row's largest magnitude, a power of two: ex2.approx.ftz(cvt.rpi.ftz(log2f(max(amax, 1e-4) / 448))),
    log2f libdevice's inlined polynomial."""
    return _log2_ceil_scale(Ops(B), amax)


IndexerQuantizeScale = _specialized("IndexerQuantizeScale", (), lambda S: ((("amax", F32),), F32), _quantize_scale)


def _quantize(B, S, x):
    """The Triton kernels' ue8m0 quantisation of width f32 words: `IndexerQuantizeScale_v1` of the largest magnitude (a halving
    tree of fmaxf), then e4m3(x_i / scale); the bytes and the scale."""
    o = Ops(B)
    scale = B.call(IndexerQuantizeScale, halving_tree([o.fabs(x[i]) for i in range(S.width)], o.fmaxf))
    return tuple_of(_row(S.width, [o.e4m3(o.div(x[i], scale)) for i in range(S.width)], E4M3), scale)


IndexerQuantize = _specialized("IndexerQuantize", ("width",),
                               lambda S: ((("x", Array(S.width, F32)),), Tuple(Array(S.width, E4M3), F32)), _quantize)


# --- the key -----------------------------------------------------------------------------------------------------------------

def _check_row(width: int, rope_width: int) -> None:
    if not (width in (32, 64, 128) and 0 < rope_width <= width and rope_width % 2 == 0):
        raise ValueError(f"the indexer's rows are 32 x one, two or four warps with an even rotary prefix (width={width}, "
                         f"rope_width={rope_width})")


#: the widest key traced as one circuit; a wider one is its Calls, whose whole trace outgrows a worker's memory
TRACED_KEY_WIDTH = 32


def _key_sig(S):
    return ((("key", Array(S.width, BF16)), ("weight", Array(S.width, F32)), ("bias", Array(S.width, F32)),
             ("rotary", Array(S.rope_width, BF16))), Tuple(Array(S.width, E4M3), F32))


def _key(B, S, key, weight, bias, rotary):
    """One key slot: x = f32(key); its LayerNorm, mean and variance `div.full(sum, width)` over each warp's butterfly then the
    warps' tree, the squares' first level contracted, rstd = rsqrt.approx.ftz(eps + var), n = fma(d * rstd, w, b); the rotation
    of its first rope_width; then the ue8m0 quantisation (`IndexerQuantize_v1`): the slot's e4m3 bytes and its f32 scale."""
    _check_row(S.width, S.rope_width)
    if not float(np.float32(S.epsilon)) >= 2.0 ** -126:
        raise ValueError(f"IndexerKey: epsilon {S.epsilon} below 2^-126, where rsqrt.approx.ftz and RsqrtApprox part")
    o = Ops(B)
    eps = o.word(f32_bits(S.epsilon))
    x = [o.cvt(key[i]) for i in range(S.width)]
    warps = range(S.width // WARP)
    n = o.word(f32_bits(S.width))
    rcp = o.rcp(n)
    mean = o.mul(o.scale_a(halving_tree([halving_tree(x[WARP * g:WARP * g + WARP], o.add) for g in warps], o.add), n), rcp)
    nmean = o.neg(mean)
    d = [o.add(x[i], nmean) for i in range(S.width)]
    sq = [halving_tree([o.fma(d[WARP * g + t], d[WARP * g + t], o.mul(d[WARP * g + t + 16], d[WARP * g + t + 16]))
                        for t in range(16)], o.add) for g in warps]
    var = o.mul(o.scale_a(halving_tree(sq, o.add), n), rcp)
    rstd = o.rsqrt(o.add(eps, var))
    normed = [o.fma(o.mul(d[i], rstd), weight[i], bias[i]) for i in range(S.width)]
    return B.call(bind(IndexerQuantize, width=S.width), _row(S.width, rotate(o, normed, rotary, S.rope_width)))


IndexerKey = _definition("IndexerKey", ("width", "rope_width", "epsilon"), _key_sig, _key, lambda S: S.width <= TRACED_KEY_WIDTH,
                         _key.__doc__)


# --- the query ---------------------------------------------------------------------------------------------------------------

def _head_sig(S):
    return ((("query", Array(S.width, BF16)), ("rotary", Array(S.rope_width, BF16)), ("weight", BF16)),
            Tuple(Array(S.width, E4M3), F32))


def _query_head(B, S, query, rotary, weight):
    """One (token, head): x the rotation of f32(query)'s first rope_width. "triton": `IndexerQuantize_v1`(x) and the weight
    f32(heads^-0.5) * (f32(width^-0.5) * (scale * f32(w))). "cute_dsl": amax = fmaxf of 1e-4 and every |x_i|, e = (amax *
    f32(1/448) + 0x7FFFFF) & 0x7F800000 and inv = 0x7F000000 - e as bits, q = e4m3(x_i * inv), the weight (f32(w) * e) *
    f32(width^-0.5 heads^-0.5)."""
    _check_row(S.width, S.rope_width)
    if S.routine not in QUERY_ROUTINES:
        raise ValueError(f"IndexerQueryHead: routine is one of {QUERY_ROUTINES} ({S.routine!r})")
    o = Ops(B)
    if S.routine == TRITON:
        x = rotate(o, [o.cvt(query[i]) for i in range(S.width)], rotary, S.rope_width)
        qs = B.call(bind(IndexerQuantize, width=S.width), _row(S.width, x))
        w = o.mul(o.word(f32_bits(S.heads ** -0.5)), o.mul(o.word(f32_bits(S.width ** -0.5)), o.mul(qs[1], o.cvt(weight))))
        return tuple_of(qs[0], w)
    x = rotate(o, [o.cvt(query[i]) for i in range(S.width)], rotary, S.rope_width)
    amax = o.fmaxf(o.word(F_1EM4), halving_tree([o.fabs(v) for v in x], o.fmaxf))
    e = o.iand(o.iadd(o.mul(amax, o.word(F_INV448)), o.word(MANT)), o.word(EXP))
    inv = o.isub(o.word(INV_EXP), e)
    w = o.mul(o.mul(o.cvt(weight), e), o.word(f32_bits(S.width ** -0.5 * S.heads ** -0.5)))
    return tuple_of(_row(S.width, [o.e4m3(o.mul(v, inv)) for v in x], E4M3), w)


IndexerQueryHead = _definition("IndexerQueryHead", ("width", "rope_width", "heads", "routine"), _head_sig, _query_head,
                               lambda S: S.routine == TRITON, _query_head.__doc__)


def _query_sig(S):
    return ((("query", Array(S.heads, Array(S.width, BF16))), ("rotary", Array(S.rope_width, BF16)),
             ("weights", Array(S.heads, BF16))), Tuple(Array(S.heads, Array(S.width, E4M3)), Array(S.heads, F32)))


def _query(B, S, query, rotary, weights):
    """A token's heads: head h `IndexerQueryHead_v1` of query[h], the token's rotary row and weights[h]."""
    head = bind(IndexerQueryHead, width=S.width, rope_width=S.rope_width, heads=S.heads, routine=S.routine)
    parts = [B.call(head, query[h], rotary, weights[h]) for h in range(S.heads)]
    return tuple_of(Coll(Array(S.heads, Array(S.width, E4M3)), concat([p[0].refs for p in parts])),
                    Coll(Array(S.heads, F32), concat([p[1].refs for p in parts])))


IndexerQuery = _definition("IndexerQuery", ("heads", "width", "rope_width", "routine"), _query_sig, _query,
                           lambda S: S.routine == TRITON, _query.__doc__)


# --- the logits --------------------------------------------------------------------------------------------------------------

def _logit_sig(S):
    return ((("query", Array(S.heads, Array(S.width, E4M3))), ("weights", Array(S.heads, F32)), ("key", Array(S.width, E4M3)),
             ("scale", F32)), F32)


def _logit(B, S, query, weights, key, scale):
    """One logit: per head h, acc[h] = width/32 e4m3 k32 dot steps from +0 in ascending k (the key row as A, the head's query as
    B). "deepgemm_wgmma": lane c holds heads 2c + p + 8j; each of its two sums starts fma(relu[h0] w[h0], relu[h1] w[h1]) (nvcc's
    contraction) and adds fma(relu[h], w[h], .) in ascending j; v_c = (s0 + s1) * scale; (v0 + v1) + (v2 + v3).
    "deepgemm_tcgen05": lane h mod 4 sums fma(acc[h] + |acc[h]|, w[h], .) from +0 in ascending h; ((s0 + s2) + (s1 + s3)) * 0.5
    * scale."""
    if not (S.heads > 0 and S.heads % 8 == 0 and S.width > 0 and S.width % 32 == 0):
        raise ValueError(f"IndexerLogitsElement: heads % 8 == 0 and width % 32 == 0 (heads={S.heads}, width={S.width})")
    if S.routine not in LOGIT_ROUTINES:
        raise ValueError(f"IndexerLogitsElement: routine is one of {LOGIT_ROUTINES} ({S.routine!r})")
    tcgen05 = S.routine == TCGEN05
    o = Ops(B, BG.BlackwellE4m3QmmaDot32 if tcgen05 else BG.HopperE4m3QgmmaDot32)
    zero = o.word(0)
    acc = []
    for h in range(S.heads):
        a = o.word(0)
        for s in range(S.width // 32):
            a = o.dot(a, key[32 * s:32 * s + 32], query[h][32 * s:32 * s + 32])
        acc.append(o.add(a, o.fabs(a)) if tcgen05 else o.fmaxf(a, zero))
    if tcgen05:
        lanes = []
        for lane in range(4):
            s = o.word(0)
            for h in range(lane, S.heads, 4):
                s = o.fma(acc[h], weights[h], s)
            lanes.append(s)
        return o.mul(o.mul(o.add(o.add(lanes[0], lanes[2]), o.add(lanes[1], lanes[3])), o.word(F_HALF)), scale)
    v = []
    for c in range(4):
        sums = []
        for pair in (0, 1):
            hs = [2 * c + pair + 8 * j for j in range(S.heads // 8)]
            if len(hs) > 1:
                s, rest = o.fma(acc[hs[0]], weights[hs[0]], o.mul(acc[hs[1]], weights[hs[1]])), hs[2:]
            else:
                s, rest = o.mul(acc[hs[0]], weights[hs[0]]), hs[1:]
            for h in rest:
                s = o.fma(acc[h], weights[h], s)
            sums.append(s)
        v.append(o.mul(o.add(sums[0], sums[1]), scale))
    return o.add(o.add(v[0], v[1]), o.add(v[2], v[3]))


IndexerLogitsElement = _definition("IndexerLogitsElement", ("heads", "width", "routine"), _logit_sig, _logit,
                                   lambda S: S.routine == WGMMA, _logit.__doc__)


def _shared_width(S) -> Array:
    """The query's bits, then the weights': what a row's keys share."""
    return Array(S.heads * S.width * 8 + S.heads * 32, BIT)


def _cut_sig(S):
    return (("shared", _shared_width(S)), ("key", Array(S.width, E4M3)), ("scale", F32)), F32


def _wgmma_gates(S):
    return _gates(IndexerLogitsElement.inner, SimpleNamespace(heads=S.heads, width=S.width, routine=WGMMA), F32)


IndexerLogitsShared, IndexerLogitsKey = EW.shared_specialized(
    ("IndexerLogitsShared", "IndexerLogitsKey"), 1, ("heads", "width"), _wgmma_gates, _cut_sig, 0,
    ("the gates of IndexerLogitsElement_v1 under deepgemm_wgmma that read only the query and weights (shared: their bits), once "
     "a row of keys",
     "IndexerLogitsElement_v1 under deepgemm_wgmma on one key, from the shared operand's own gates (shared d)"))


def _logits_sig(S):
    return ((("query", Array(S.heads, Array(S.width, E4M3))), ("weights", Array(S.heads, F32)),
             ("keys", Array(S.keys, Array(S.width, E4M3))), ("scales", Array(S.keys, F32))), Array(S.keys, F32))


def _logits(B, S, query, weights, keys, scales):
    """One query token's logits over its keys: logit n is `IndexerLogitsElement_v1` of key n and its scale. "deepgemm_wgmma":
    `IndexerLogitsShared_v1` once a row and a batch of `IndexerLogitsKey_v1` over the keys, so the description is the same at
    every key count."""
    if S.routine == WGMMA:
        shared = Coll(_shared_width(S), concat([query.refs, weights.refs]))
        own = B.call(bind(IndexerLogitsShared, heads=S.heads, width=S.width), shared)
        return B.batch(bind(IndexerLogitsKey, heads=S.heads, width=S.width), shared, keys, scales, own, axes=(None, 0, 0, None))
    return B.batch(bind(IndexerLogitsElement, heads=S.heads, width=S.width, routine=S.routine), query, weights, keys, scales,
                   axes=(None, None, 0, 0))


IndexerLogits = CompositeDefinition("IndexerLogits", 1, ("keys", "heads", "width", "routine"), _logits_sig, _logits,
                                    doc=_logits.__doc__, conformance=_CONF)


# --- the latent row's norm ---------------------------------------------------------------------------------------------------

def _norm_row(S) -> Array:
    if not (S.width >= 2 * THREADS and S.width & (S.width - 1) == 0):
        raise ValueError(f"the latent norm's {THREADS} threads take a power-of-two row of at least {2 * THREADS} (width={S.width})")
    if not float(np.float32(S.epsilon)) >= 2.0 ** -126:
        raise ValueError(f"the latent norm's epsilon {S.epsilon} is below 2^-126, where rsqrt.approx.ftz and RsqrtApprox part")
    return Array(S.width, BF16)


def _registers(width: int) -> list[list[int]]:
    """Thread t's elements in register order: width / 128 of them, runs of at most 8 contiguous ones a whole round of threads
    apart."""
    E = width // THREADS
    V = min(E, 8)
    return [[(k // V) * THREADS * V + V * t + k % V for k in range(E)] for t in range(THREADS)]


def _mean_rsqrt(o: Ops, S, total) -> Coll:
    n = o.word(f32_bits(S.width))
    return o.rsqrt(o.add(o.word(f32_bits(S.epsilon)), o.mul(o.scale_a(total, n), o.rcp(n))))


def _scale_words(o: Ops, S, x: list) -> Coll:
    """The row's scale from its f32 words: each thread's FMA chain over its registers, the first square contracted into the
    second, each warp's butterfly, the warps' tree, then `_mean_rsqrt`."""
    lanes = []
    for registers in _registers(S.width):
        v = [x[i] for i in registers]
        s = o.fma(v[0], v[0], o.mul(v[1], v[1]))
        for e in v[2:]:
            s = o.fma(e, e, s)
        lanes.append(s)
    return _mean_rsqrt(o, S, halving_tree([halving_tree(lanes[WARP * g:WARP * g + WARP], o.add) for g in range(THREADS // WARP)],
                                          o.add))


def _norm(B, S, x, weight):
    """The fused norm kernel's RMSNorm of one row: r = rsqrt.approx.ftz(epsilon + div.full(sum of squares, width)), the sum each
    of 128 threads' FMA chain, the warps' butterflies and their tree; y_i = bf16((r * f32(x_i)) * f32(weight_i))."""
    o = Ops(B)
    xf = [o.cvt(x[i]) for i in range(S.width)]
    r = _scale_words(o, S, xf)
    return _row(S.width, [o.bf16(o.mul(o.mul(r, xf[i]), o.cvt(weight[i]))) for i in range(S.width)], BF16)


LatentCacheNorm = _specialized("LatentCacheNorm", ("width", "epsilon"),
                               lambda S: ((("x", _norm_row(S)), ("weight", _norm_row(S))), _norm_row(S)), _norm)


def _scale_end(B, S, total):
    """rsqrt.approx.ftz(epsilon + div.full(sum, width)), `div.full` its two MUFU pieces and their product, width and epsilon
    folded."""
    return _mean_rsqrt(Ops(B), S, total)


LatentCacheScaleEnd = _specialized("LatentCacheScaleEnd", ("width", "epsilon"), lambda S: ((("sum", F32),), F32), _scale_end)
LatentCacheScaleEnd.build = own_gates(LatentCacheScaleEnd)  # type: ignore[attr-defined]


def _scale_traced(B, S, x):
    """`LatentCacheNorm_v1`'s scale r of a row, one traced circuit."""
    o = Ops(B)
    return _scale_words(o, S, [o.cvt(x[i]) for i in range(S.width)])


LatentCacheScaleTraced = _specialized("LatentCacheScaleTraced", ("width", "epsilon"), lambda S: ((("x", _norm_row(S)),), F32),
                                       _scale_traced)


def _scale(B, S, x):
    """`LatentCacheNorm_v1`'s scale r of a row, as Calls whose description does not grow with the row: register k of every
    thread is one row of a batch, `RmsNormRegisterSquares_v1` for the first two and `RmsNormRegisterSquareAccumulate_v1` for
    each next; the warps' butterflies and their tree are `F32Add`s; then `LatentCacheScaleEnd_v1`."""
    registers = _registers(S.width)
    stride = registers[1][0] - registers[0][0]

    def register(k: int) -> Coll:
        return Coll(Array(THREADS, BF16), strided_view(x, 16 * registers[0][k], 16, 16 * stride, 1, 16 * THREADS))
    s = B.batch(RmsNormRegisterSquares, register(0), register(1), axes=(0, 0))
    for k in range(2, len(registers[0])):
        s = B.batch(RmsNormRegisterSquareAccumulate, register(k), s, axes=(0, 0))
    add = Ops(B).add
    warps = [halving_tree([s[t] for t in range(WARP * g, WARP * (g + 1))], add) for g in range(THREADS // WARP)]
    return B.call(bind(LatentCacheScaleEnd, width=S.width, epsilon=S.epsilon), halving_tree(warps, add))


LatentCacheScale = CompositeDefinition("LatentCacheScale", 1, ("width", "epsilon"), lambda S: ((("x", _norm_row(S)),), F32), _scale,
                                       doc=_scale.__doc__, conformance=_CONF)


# --- the latent cache row ----------------------------------------------------------------------------------------------------

def _latent_sig(S):
    K, R = S.latent_width, S.rope_width
    kv, w, cs = ("kv", Array(K + R, BF16)), ("weight", Array(K, BF16)), ("rotary", Array(R, BF16))
    row = Array(K + R, BF16)
    if S.format == "bf16":
        return (kv, w, cs), row
    if S.format == "e4m3":
        return (kv, w, cs, ("scale", F32)), Tuple(row, Array(K + R, E4M3))
    if S.format == "e4m3_tiles":
        return (kv, w, cs), Tuple(row, Array(K, E4M3), Array(K // S.group_size, F32))
    raise ValueError(f"LatentCacheRow: format is one of {FORMATS} ({S.format!r})")


def _check_latent(S) -> None:
    K, R, tile = S.latent_width, S.rope_width, S.group_size
    if not (K >= 256 and K & (K - 1) == 0 and R > 0 and R % 2 == 0):
        raise ValueError(f"LatentCacheRow: a power-of-two norm row of at least 256 and an even rotary width (latent_width={K}, "
                         f"rope_width={R})")
    if tile != (tile if S.format == "e4m3_tiles" else None) or (
            tile is not None and not (tile >= WARP and tile & (tile - 1) == 0 and K % tile == 0)):
        raise ValueError(f"LatentCacheRow: group_size is a power of two from {WARP} dividing latent_width under 'e4m3_tiles', "
                         f"else None (group_size={tile})")


def _latent(B, S, kv, weight, rotary, scale=None):
    """One token's latent row, [kv_c | k_pe]: r = rsqrt(eps + mean of squares) of kv's first latent_width words
    (`LatentCacheScale_v1`), y_i = (r * f32(kv_i)) * f32(w_i), kv_c = bf16(y), k_pe = `_latent_rope` of its last rope_width.
    "bf16": `LatentCacheNorm_v1` and the rope. "e4m3": the cache's bytes e4m3(div.full(v, scale)) of y and of each rotated pair's f32
    before its rounding, fma(x0, cos, -(x1 sin)) and fma(x0, sin, x1 cos). "e4m3_tiles": `QuantizeGroup` (routine ds_mla) of each tile of y."""
    _check_latent(S)
    o, K, R = Ops(B), S.latent_width, S.rope_width
    if S.format == "bf16":
        kvc = B.call(bind(LatentCacheNorm, width=K, epsilon=S.epsilon), kv[0:K], weight)
        kpe = B.call(_latent_rope(R), kv[K:K + R], rotary)
        return Coll(Array(K + R, BF16), concat([kvc.refs, kpe.refs]))
    tiles = S.format == "e4m3_tiles"
    r = B.call(bind(LatentCacheScaleTraced if tiles else LatentCacheScale, width=K, epsilon=S.epsilon), kv[0:K])
    y = [o.mul(o.mul(r, o.cvt(kv[i])), o.cvt(weight[i])) for i in range(K)]
    if tiles:
        T = S.group_size
        kvc = [o.bf16(v) for v in y]
        kpe = B.call(_latent_rope(R), kv[K:K + R], rotary)
        tile = bind(QuantizeGroup, group_size=T, scaling="absmax", routine="ds_mla")
        parts = [B.call(tile, _row(T, y[j * T:(j + 1) * T])) for j in range(K // T)]
        return tuple_of(Coll(Array(K + R, BF16), concat([*(v.refs for v in kvc), kpe.refs])),
                        Coll(Array(K, E4M3), concat([p[0].refs for p in parts])),
                        Coll(Array(K // T, F32), concat([p[1].refs for p in parts])))
    kpe = B.call(_latent_rope(R), kv[K:K + R], rotary)
    rot = []
    for i in range(R // 2):
        x0, x1 = o.cvt(kv[K + 2 * i]), o.cvt(kv[K + 2 * i + 1])
        c, s = o.cvt(rotary[i]), o.cvt(rotary[R // 2 + i])
        rot += [o.fma(x0, c, o.neg(o.mul(x1, s))), o.fma(x0, s, o.mul(x1, c))]
    rcp = o.rcp(scale)
    q = [o.e4m3(o.mul(o.scale_a(v, scale), rcp)) for v in y + rot]
    latent = concat([*(o.bf16(v).refs for v in y), kpe.refs])
    return tuple_of(Coll(Array(K + R, BF16), latent), _row(K + R, q, E4M3))


LatentCacheRow = CompositeDefinition("LatentCacheRow", 1, ("latent_width", "rope_width", "epsilon", "format", "group_size"),
                                     _latent_sig, _latent, doc=_latent.__doc__, conformance=_CONF)


# --- the launch rule ---------------------------------------------------------------------------------------------------------

#: the cache dtype vLLM serves -> the latent row's format and group_size
CACHE_FORMATS = {"auto": ("bf16", None), "bf16": ("bf16", None), "fp8": ("e4m3", None), "fp8_ds_mla": ("e4m3_tiles", 128)}


def launch(capability: tuple[int, int], kv_cache_dtype: str, *, rope_width: int, latent_width: int,
           epsilon: float, index_heads: int, index_width: int, index_epsilon: float, keys: int = 1) -> dict[str, dict]:
    """Each Definition's statics for one sparse-attention layer's launches on a GPU of compute ``capability``: the fused query
    kernel is the CuTe DSL one from 10.0 and the Triton one below; DeepGEMM's logits are its tcgen05 kernel on 10.x and its
    wgmma one on 9.x; the latent row's format is the cache dtype's."""
    if capability[0] not in (9, 10):
        raise ValueError(f"the indexer's kernels run on compute capability 9.x or 10.x ({capability})")
    if kv_cache_dtype not in CACHE_FORMATS:
        raise ValueError(f"no latent row for the cache dtype {kv_cache_dtype!r} ({sorted(CACHE_FORMATS)})")
    fmt, tile = CACHE_FORMATS[kv_cache_dtype]
    return {
        "IndexerKey": dict(width=index_width, rope_width=rope_width, epsilon=index_epsilon),
        "IndexerQuery": dict(heads=index_heads, width=index_width, rope_width=rope_width,
                             routine=CUTE_DSL if capability >= (10, 0) else TRITON),
        "IndexerLogits": dict(keys=keys, heads=index_heads, width=index_width,
                              routine=TCGEN05 if capability[0] == 10 else WGMMA),
        "LatentCacheRow": dict(latent_width=latent_width, rope_width=rope_width, epsilon=epsilon, format=fmt, group_size=tile),
    }
