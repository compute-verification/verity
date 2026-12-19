"""The sparse-attention indexer and the two rows written beside it: the indexer's key row and query heads, quantised to e4m3
under a power-of-two scale, the logits of one query token over its keys, the latent cache row, and the attention's e4m3 query.

    IndexerKey_v1{D, R, EPS}                 (key: D bf16, weight, bias: D f32, rotary: R bf16) -> (D e4m3, f32)
    IndexerQueryHead_v1{D, R, H, ROUTINE}    (query: D bf16, rotary: R bf16, weight: bf16) -> (D e4m3, f32)
    IndexerQuery_v1{H, D, R, ROUTINE}        (query: H x D bf16, rotary: R bf16, weights: H bf16) -> (H x D e4m3, H f32)
    MqaLogit_v1{H, D, ARCHITECTURE}          (query: H x D e4m3, weights: H f32, key: D e4m3, scale: f32) -> f32
    MqaLogits_v1{N, H, D, ARCHITECTURE}      (query, weights, keys: N x D e4m3, scales: N f32) -> N f32
    LatentRow_v1{KVL, R, EPS, FORMAT, TILE}  (kv: KVL + R bf16, weight: KVL bf16, rotary: R bf16[, scale: f32]) -> rows
    MlaQueryHead_v1{NOPE, R, SCALE}          (nope: NOPE bf16, rope: R bf16, rotary: R bf16) -> NOPE + R e4m3
    MlaQuery_v1{H, NOPE, R, SCALE}           a token's H heads of it

``rotary`` is the token's rotary cache row, [cos 0..R/2-1 | sin 0..R/2-1] bf16; every rotation but the latent row's is the
interleaved one (`rotate`). ``ROUTINE`` is the query kernel: "triton" (the ue8m0 scale of `DsaUe8m0Quant`, the quotient
rounded) or "cutedsl" (the scale from amax's exponent bits, the value times its inverse). ``ARCHITECTURE`` is the logits
kernel's tensor-core generation: "hopper" (wgmma, each lane's first two heads contracted) or "blackwell" (tcgen05, four lanes of
twice the ReLU). ``FORMAT`` is the latent cache's: "bf16" ([norm | rope] bf16), "e4m3" (every value over the layer's scale)
or "e4m3_tiles" (the norm's values over a scale per ``TILE``, then the rope as bf16); ``TILE`` is None but for "e4m3_tiles".
The key, the "triton" query and the "hopper" logit are each one traced circuit (`_definition`), constants folded and every
shared value computed once; the rest are Calls. `launch` binds the statics from a launch; `indexer_reference` is the
reference.
"""
from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, ZERO
from verity.circuits.boolean.trace import emit, trace
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.evaluation import bits as BS
from verity.circuits.ops.boolean import cast as BC
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.refs import Coll, concat, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["IndexerKey", "IndexerQuery", "IndexerQueryHead", "LatentRow", "MlaQuery", "MlaQueryHead", "MqaLogit", "MqaLogits",
           "MqaLogitsKey", "MqaLogitsQuery", "launch"]

BIT = BL.BIT
BF16, F32, E4M3 = Array(16, BIT), Array(32, BIT), Array(8, BIT)
ROUTINES = ("triton", "cutedsl")
ARCHITECTURES = ("hopper", "blackwell")
FORMATS = ("bf16", "e4m3", "e4m3_tiles")
WARP = 32
_CONF = "exact-model-tested"

#: f32(1e-4); f32(1/448), the nearest f32; amax's exponent carry and mask; 2^254 / 2^e's exponent field
F_1EM4, F_INV448, MANT, EXP, INV_EXP = 0x38D1B717, 0x3B124925, 0x007FFFFF, 0x7F800000, 0x7F000000
F_HALF = 0x3F000000


def f32_bits(v: float) -> int:
    return int(np.float32(v).view(np.uint32))


# --- the steps a body takes -------------------------------------------------------------------------------------------------

def _owned():
    """The integer and rounding steps, the quantisers and the norm and rope pieces other operations own."""
    from op_circuits.registry import boolean_dsa as BD
    from op_circuits.registry import boolean_dsa_ds_mla as BDM
    from op_circuits.registry import boolean_dsa_norm as BDN
    from op_circuits.registry import boolean_rope as BR

    return dict(iand=BD.U32AndV2, isub=BD.I32SubV2, i2f=BD.I32ToF32V2, ceil=BD.F32CeilFtzV2, ue8m0=BD.DsaUe8m0QuantV2,
                tile=BDM.DsMlaFp8TileV2, norm=BDN.DsaRMSNormV2, sumsq_traced=BDN.DsaRMSNormSumSqV2,
                sumsq=BDN.DsaRMSNormSumSqV3, rope=BR.RoPEHeadGptJ)


STEPS = dict(cvt=BC.Bf16ToF32, add=EW.F32Add, mul=EW.F32Mul, fma=EW.F32Fma, div=EW.F32Div, rcp=BM.DivFullRcp,
             scale_a=BM.DivFullScaleA, rsqrt=BM.RsqrtApprox, fabs=SC.F32Fabs, fmaxf=SC.F32Fmaxf, e4m3=SC.F32ToE4m3Sat,
             iadd=EW.I32Add, neg=SC.F32Neg, bf16=BG.F2fpBf16)


class Ops:
    """``o.<step>(*colls)`` a Call of that step's Boolean Definition; ``o.word(bits)`` a 32-bit constant, one Call per word."""

    def __init__(self, B, dot=BG.HopperE4m3QgmmaDot32):
        self.B, self._steps, self._words = B, {**STEPS, **_owned(), "dot": dot}, {}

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

def _replay(c: BS.Compiled, C, args: list) -> list:
    """The compiled body ``c``'s gates on ``C`` over the forms ``args``, its calls inlined: its return's forms."""
    W = [ZERO, ONE, *args] + [None] * (c.size - 2 - len(args))
    for step in c.steps:
        if step[0] == "gates":
            for kind, out, a, b in step[1]:
                for o, x, y in zip(out.tolist(), a.tolist(), b.tolist()):
                    W[o] = C.AND(W[x], W[y]) if kind == 0 else W[x] ^ W[y] if kind == 1 else NOT(W[x])
        elif step[0] == "call":
            _, child, members, base, w = step
            for m, row in enumerate(members.tolist()):
                W[base + m * w:base + (m + 1) * w] = _replay(child, C, [W[i] for i in row])
        else:
            raise TypeError(f"{c.target}: a scan is not inlined")
    return [W[i] for i in c.ret_idx.tolist()]


def _gates(inner: CompositeDefinition, S, ret) -> Callable:
    """``inner`` at S compiled, as a gate builder over its parameters' leaves, returning ``ret``'s elements."""
    c = BS.compile(bind(inner, **{k: getattr(S, k) for k in inner.statics}))
    widths = BL.elements(ret)

    def run(C, *elements):
        out, at = _replay(c, C, [f for e in elements for f in e]), 0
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


# --- the key -----------------------------------------------------------------------------------------------------------------

def _check_row(D: int, R: int) -> None:
    if not (D in (32, 64, 128) and 0 < R <= D and R % 2 == 0):
        raise ValueError(f"the indexer's rows are 32 x one, two or four warps with an even rotary prefix (D={D}, R={R})")


def _key_sig(S):
    return ((("key", Array(S.D, BF16)), ("weight", Array(S.D, F32)), ("bias", Array(S.D, F32)), ("rotary", Array(S.R, BF16))),
            Tuple(Array(S.D, E4M3), F32))


def _key(B, S, key, weight, bias, rotary):
    """One key slot: x = f32(key); its LayerNorm, mean and variance `div.full(sum, D)` over each warp's butterfly then the warps'
    tree, the squares' first level contracted, rstd = rsqrt.approx.ftz(eps + var), n = fma(d * rstd, w, b); the rotation of its
    first R; then the ue8m0 quantisation (`DsaUe8m0Quant{N=D}`): the slot's D e4m3 bytes and its f32 scale."""
    _check_row(S.D, S.R)
    if not float(np.float32(S.EPS)) >= 2.0 ** -126:
        raise ValueError(f"IndexerKey: EPS {S.EPS} below 2^-126, where rsqrt.approx.ftz and RsqrtApprox part")
    o = Ops(B)
    eps = o.word(f32_bits(S.EPS))
    x = [o.cvt(key[i]) for i in range(S.D)]
    warps = range(S.D // WARP)
    n = o.word(f32_bits(S.D))
    rcp = o.rcp(n)
    mean = o.mul(o.scale_a(halving_tree([halving_tree(x[WARP * g:WARP * g + WARP], o.add) for g in warps], o.add), n), rcp)
    nmean = o.neg(mean)
    d = [o.add(x[i], nmean) for i in range(S.D)]
    sq = [halving_tree([o.fma(d[WARP * g + t], d[WARP * g + t], o.mul(d[WARP * g + t + 16], d[WARP * g + t + 16]))
                        for t in range(16)], o.add) for g in warps]
    var = o.mul(o.scale_a(halving_tree(sq, o.add), n), rcp)
    rstd = o.rsqrt(o.add(eps, var))
    normed = [o.fma(o.mul(d[i], rstd), weight[i], bias[i]) for i in range(S.D)]
    return B.call(bind(o._steps["ue8m0"], N=S.D), _row(S.D, rotate(o, normed, rotary, S.R)))


IndexerKey = _definition("IndexerKey", ("D", "R", "EPS"), _key_sig, _key, lambda S: True, _key.__doc__)


# --- the query ---------------------------------------------------------------------------------------------------------------

def _head_sig(S):
    return (("query", Array(S.D, BF16)), ("rotary", Array(S.R, BF16)), ("weight", BF16)), Tuple(Array(S.D, E4M3), F32)


def _query_head(B, S, query, rotary, weight):
    """One (token, head): x the rotation of f32(query)'s first R. "triton": `DsaUe8m0Quant{N=D}`(x) and the weight
    f32(H^-0.5) * (f32(D^-0.5) * (scale * f32(w))). "cutedsl": amax = fmaxf of 1e-4 and every |x_i|, e = (amax * f32(1/448)
    + 0x7FFFFF) & 0x7F800000 and inv = 0x7F000000 - e as bits, q = e4m3(x_i * inv), the weight (f32(w) * e) * f32(D^-0.5 H^-0.5)."""
    _check_row(S.D, S.R)
    if S.ROUTINE not in ROUTINES:
        raise ValueError(f"IndexerQueryHead: ROUTINE is one of {ROUTINES} ({S.ROUTINE!r})")
    o = Ops(B)
    if S.ROUTINE == "triton":
        qs = B.call(bind(o._steps["ue8m0"], N=S.D), _row(S.D, rotate(o, [o.cvt(query[i]) for i in range(S.D)], rotary, S.R)))
        w = o.mul(o.word(f32_bits(S.H ** -0.5)), o.mul(o.word(f32_bits(S.D ** -0.5)), o.mul(qs[1], o.cvt(weight))))
        return tuple_of(qs[0], w)
    x = rotate(o, [o.cvt(query[i]) for i in range(S.D)], rotary, S.R)
    amax = o.fmaxf(o.word(F_1EM4), halving_tree([o.fabs(v) for v in x], o.fmaxf))
    e = o.iand(o.iadd(o.mul(amax, o.word(F_INV448)), o.word(MANT)), o.word(EXP))
    inv = o.isub(o.word(INV_EXP), e)
    w = o.mul(o.mul(o.cvt(weight), e), o.word(f32_bits(S.D ** -0.5 * S.H ** -0.5)))
    return tuple_of(_row(S.D, [o.e4m3(o.mul(v, inv)) for v in x], E4M3), w)


IndexerQueryHead = _definition("IndexerQueryHead", ("D", "R", "H", "ROUTINE"), _head_sig, _query_head,
                               lambda S: S.ROUTINE == "triton", _query_head.__doc__)


def _query_sig(S):
    return ((("query", Array(S.H, Array(S.D, BF16))), ("rotary", Array(S.R, BF16)), ("weights", Array(S.H, BF16))),
            Tuple(Array(S.H, Array(S.D, E4M3)), Array(S.H, F32)))


def _query(B, S, query, rotary, weights):
    """A token's H heads: head h `IndexerQueryHead_v1{D, R, H, ROUTINE}` of query[h], the token's rotary row and weights[h]."""
    head = bind(IndexerQueryHead, D=S.D, R=S.R, H=S.H, ROUTINE=S.ROUTINE)
    parts = [B.call(head, query[h], rotary, weights[h]) for h in range(S.H)]
    return tuple_of(Coll(Array(S.H, Array(S.D, E4M3)), concat([p[0].refs for p in parts])),
                    Coll(Array(S.H, F32), concat([p[1].refs for p in parts])))


IndexerQuery = _definition("IndexerQuery", ("H", "D", "R", "ROUTINE"), _query_sig, _query, lambda S: S.ROUTINE == "triton",
                           _query.__doc__)


# --- the logits --------------------------------------------------------------------------------------------------------------

def _logit_sig(S):
    return (("query", Array(S.H, Array(S.D, E4M3))), ("weights", Array(S.H, F32)), ("key", Array(S.D, E4M3)), ("scale", F32)), F32


def _logit(B, S, query, weights, key, scale):
    """One logit: per head h, acc[h] = D/32 e4m3 k32 dot steps from +0 in ascending k (the key row as A, the head's query as B).
    "hopper": lane c holds heads 2c + p + 8j; each of its two sums starts fma(relu[h0] w[h0], relu[h1] w[h1]) (nvcc's contraction)
    and adds fma(relu[h], w[h], .) in ascending j; v_c = (s0 + s1) * scale; (v0 + v1) + (v2 + v3). "blackwell": lane h mod 4 sums
    fma(acc[h] + |acc[h]|, w[h], .) from +0 in ascending h; ((s0 + s2) + (s1 + s3)) * 0.5 * scale."""
    if not (S.H > 0 and S.H % 8 == 0 and S.D > 0 and S.D % 32 == 0):
        raise ValueError(f"MqaLogit: H % 8 == 0 and D % 32 == 0 (H={S.H}, D={S.D})")
    if S.ARCHITECTURE not in ARCHITECTURES:
        raise ValueError(f"MqaLogit: ARCHITECTURE is one of {ARCHITECTURES} ({S.ARCHITECTURE!r})")
    blackwell = S.ARCHITECTURE == "blackwell"
    o = Ops(B, BG.BlackwellE4m3QmmaDot32 if blackwell else BG.HopperE4m3QgmmaDot32)
    zero = o.word(0)
    acc = []
    for h in range(S.H):
        a = o.word(0)
        for s in range(S.D // 32):
            a = o.dot(a, key[32 * s:32 * s + 32], query[h][32 * s:32 * s + 32])
        acc.append(o.add(a, o.fabs(a)) if blackwell else o.fmaxf(a, zero))
    if blackwell:
        lanes = []
        for lane in range(4):
            s = o.word(0)
            for h in range(lane, S.H, 4):
                s = o.fma(acc[h], weights[h], s)
            lanes.append(s)
        return o.mul(o.mul(o.add(o.add(lanes[0], lanes[2]), o.add(lanes[1], lanes[3])), o.word(F_HALF)), scale)
    v = []
    for c in range(4):
        sums = []
        for pair in (0, 1):
            hs = [2 * c + pair + 8 * j for j in range(S.H // 8)]
            if len(hs) > 1:
                s, rest = o.fma(acc[hs[0]], weights[hs[0]], o.mul(acc[hs[1]], weights[hs[1]])), hs[2:]
            else:
                s, rest = o.mul(acc[hs[0]], weights[hs[0]]), hs[1:]
            for h in rest:
                s = o.fma(acc[h], weights[h], s)
            sums.append(s)
        v.append(o.mul(o.add(sums[0], sums[1]), scale))
    return o.add(o.add(v[0], v[1]), o.add(v[2], v[3]))


MqaLogit = _definition("MqaLogit", ("H", "D", "ARCHITECTURE"), _logit_sig, _logit, lambda S: S.ARCHITECTURE == "hopper",
                       _logit.__doc__)


def _shared_width(S) -> Array:
    """The query's bits, then the weights': what a row's keys share."""
    return Array(S.H * S.D * 8 + S.H * 32, BIT)


def _cut_sig(S):
    return (("shared", _shared_width(S)), ("key", Array(S.D, E4M3)), ("scale", F32)), F32


def _hopper_gates(S):
    return _gates(MqaLogit.inner, SimpleNamespace(H=S.H, D=S.D, ARCHITECTURE="hopper"), F32)


MqaLogitsQuery, MqaLogitsKey = EW.shared_specialized(
    ("MqaLogitsQuery", "MqaLogitsKey"), 1, ("H", "D"), _hopper_gates, _cut_sig, 0,
    ("the gates of MqaLogit_v1{H, D, 'hopper'} that read only the query and weights (shared: their bits), once a row of keys",
     "MqaLogit_v1{H, D, 'hopper'} on one key, from the shared operand's own gates (shared d)"))


def _logits_sig(S):
    return ((("query", Array(S.H, Array(S.D, E4M3))), ("weights", Array(S.H, F32)), ("keys", Array(S.N, Array(S.D, E4M3))),
             ("scales", Array(S.N, F32))), Array(S.N, F32))


def _logits(B, S, query, weights, keys, scales):
    """One query token's logits over N keys: logit n is `MqaLogit_v1{H, D, ARCHITECTURE}` of key n and its scale. "hopper":
    `MqaLogitsQuery_v1` once a row and a batch of `MqaLogitsKey_v1` over the keys, so the description is the same at every N."""
    if S.ARCHITECTURE == "hopper":
        shared = Coll(_shared_width(S), concat([query.refs, weights.refs]))
        own = B.call(bind(MqaLogitsQuery, H=S.H, D=S.D), shared)
        return B.batch(bind(MqaLogitsKey, H=S.H, D=S.D), shared, keys, scales, own, axes=(None, 0, 0, None))
    return B.batch(bind(MqaLogit, H=S.H, D=S.D, ARCHITECTURE=S.ARCHITECTURE), query, weights, keys, scales,
                   axes=(None, None, 0, 0))


MqaLogits = CompositeDefinition("MqaLogits", 1, ("N", "H", "D", "ARCHITECTURE"), _logits_sig, _logits, doc=_logits.__doc__,
                                conformance=_CONF)


# --- the latent cache row ----------------------------------------------------------------------------------------------------

def _latent_sig(S):
    kv, w, cs = ("kv", Array(S.KVL + S.R, BF16)), ("weight", Array(S.KVL, BF16)), ("rotary", Array(S.R, BF16))
    row = Array(S.KVL + S.R, BF16)
    if S.FORMAT == "bf16":
        return (kv, w, cs), row
    if S.FORMAT == "e4m3":
        return (kv, w, cs, ("scale", F32)), Tuple(row, Array(S.KVL + S.R, E4M3))
    if S.FORMAT == "e4m3_tiles":
        return (kv, w, cs), Tuple(row, Array(S.KVL, E4M3), Array(S.KVL // S.TILE, F32))
    raise ValueError(f"LatentRow: FORMAT is one of {FORMATS} ({S.FORMAT!r})")


def _check_latent(S) -> None:
    if not (S.KVL >= 256 and S.KVL & (S.KVL - 1) == 0 and S.R > 0 and S.R % 2 == 0):
        raise ValueError(f"LatentRow: a power-of-two norm row of at least 256 and an even rotary width (KVL={S.KVL}, R={S.R})")
    tile = S.TILE if S.FORMAT == "e4m3_tiles" else None
    if S.TILE != tile or (tile is not None and not (tile >= WARP and tile & (tile - 1) == 0 and S.KVL % tile == 0)):
        raise ValueError(f"LatentRow: TILE is a power of two from {WARP} dividing KVL under 'e4m3_tiles', else None (TILE={S.TILE})")


def _latent(B, S, kv, weight, rotary, scale=None):
    """One token's latent row, [kv_c | k_pe]: r = rsqrt(eps + mean of squares) of kv's first KVL words (`DsaRMSNormSumSq`),
    y_i = (r * f32(kv_i)) * f32(w_i), kv_c = bf16(y), k_pe = `RoPEHeadGptJ{R}` of its last R. "bf16": `DsaRMSNorm` and the rope.
    "e4m3": the cache's KVL + R bytes e4m3(div.full(v, scale)) of y and of each rotated pair's f32 before its rounding,
    fma(x0, cos, -(x1 sin)) and fma(x0, sin, x1 cos). "e4m3_tiles": `DsMlaFp8Tile{TILE}` of each TILE of y."""
    _check_latent(S)
    o, K = Ops(B), S.KVL
    if S.FORMAT == "bf16":
        kvc = B.call(bind(o._steps["norm"], N=K, EPS=S.EPS), kv[0:K], weight)
        kpe = B.call(bind(o._steps["rope"], D=S.R), kv[K:K + S.R], rotary)
        return Coll(Array(K + S.R, BF16), concat([kvc.refs, kpe.refs]))
    tiles = S.FORMAT == "e4m3_tiles"
    r = B.call(bind(o._steps["sumsq_traced" if tiles else "sumsq"], N=K, EPS=S.EPS), kv[0:K])
    y = [o.mul(o.mul(r, o.cvt(kv[i])), o.cvt(weight[i])) for i in range(K)]
    if tiles:
        kvc = [o.bf16(v) for v in y]
        kpe = B.call(bind(o._steps["rope"], D=S.R), kv[K:K + S.R], rotary)
        parts = [B.call(bind(o._steps["tile"], T=S.TILE), _row(S.TILE, y[j * S.TILE:(j + 1) * S.TILE])) for j in range(K // S.TILE)]
        return tuple_of(Coll(Array(K + S.R, BF16), concat([*(v.refs for v in kvc), kpe.refs])),
                        Coll(Array(K, E4M3), concat([p[0].refs for p in parts])),
                        Coll(Array(K // S.TILE, F32), concat([p[1].refs for p in parts])))
    kpe = B.call(bind(o._steps["rope"], D=S.R), kv[K:K + S.R], rotary)
    rot = []
    for i in range(S.R // 2):
        x0, x1 = o.cvt(kv[K + 2 * i]), o.cvt(kv[K + 2 * i + 1])
        c, s = o.cvt(rotary[i]), o.cvt(rotary[S.R // 2 + i])
        rot += [o.fma(x0, c, o.neg(o.mul(x1, s))), o.fma(x0, s, o.mul(x1, c))]
    rcp = o.rcp(scale)
    q = [o.e4m3(o.mul(o.scale_a(v, scale), rcp)) for v in y + rot]
    latent = concat([*(o.bf16(v).refs for v in y), kpe.refs])
    return tuple_of(Coll(Array(K + S.R, BF16), latent), _row(K + S.R, q, E4M3))


LatentRow = CompositeDefinition("LatentRow", 1, ("KVL", "R", "EPS", "FORMAT", "TILE"), _latent_sig, _latent, doc=_latent.__doc__,
                                conformance=_CONF)


# --- the attention's e4m3 query ----------------------------------------------------------------------------------------------

def _check_mla(S) -> None:
    if not (S.NOPE > 0 and S.R > 0 and S.R % 2 == 0 and S.SCALE > 0):
        raise ValueError(f"MlaQuery: a positive NOPE, an even R and a positive SCALE (NOPE={S.NOPE}, R={S.R}, SCALE={S.SCALE})")


def _mla_sig(S, heads: bool):
    x, pe, out = Array(S.NOPE, BF16), Array(S.R, BF16), Array(S.NOPE + S.R, E4M3)
    if heads:
        x, pe, out = Array(S.H, x), Array(S.H, pe), Array(S.H, out)
    return (("nope", x), ("rope", pe), ("rotary", Array(S.R, BF16))), out


def _mla_head(B, S, nope, rope, rotary):
    """One head: inv = 1 / SCALE (div.rn); [e4m3(f32(nope_i) * inv) | e4m3(r_j * inv)], r the rotation of f32(rope)."""
    _check_mla(S)
    o = Ops(B)
    inv = o.div(o.word(f32_bits(1.0)), o.word(f32_bits(S.SCALE)))
    rot = rotate(o, [o.cvt(rope[j]) for j in range(S.R)], rotary, S.R)
    return _row(S.NOPE + S.R, [o.e4m3(o.mul(v, inv)) for v in [o.cvt(nope[i]) for i in range(S.NOPE)] + rot], E4M3)


MlaQueryHead = CompositeDefinition("MlaQueryHead", 1, ("NOPE", "R", "SCALE"), lambda S: _mla_sig(S, False), _mla_head,
                                   doc=_mla_head.__doc__, conformance=_CONF)


def _mla(B, S, nope, rope, rotary):
    """A token's H heads: head h `MlaQueryHead_v1` of nope[h], rope[h] and the token's rotary row."""
    return B.batch(bind(MlaQueryHead, NOPE=S.NOPE, R=S.R, SCALE=S.SCALE), nope, rope, rotary, axes=(0, 0, None))


MlaQuery = CompositeDefinition("MlaQuery", 1, ("H", "NOPE", "R", "SCALE"), lambda S: _mla_sig(S, True), _mla, doc=_mla.__doc__,
                               conformance=_CONF)


# --- the launch rule ---------------------------------------------------------------------------------------------------------

#: the cache dtype vLLM serves -> the latent row's FORMAT and TILE
CACHE_FORMATS = {"auto": ("bf16", None), "bf16": ("bf16", None), "fp8": ("e4m3", None), "fp8_ds_mla": ("e4m3_tiles", 128)}


def launch(capability: tuple[int, int], kv_cache_dtype: str, *, heads: int, rope: int, kv_latent: int, eps: float,
           index_heads: int, index_dim: int, index_eps: float, keys: int = 1, q_scale: float = 1.0) -> dict[str, dict]:
    """Each Definition's statics for one sparse-attention layer's launches on a GPU of compute ``capability``: the fused query
    kernel is the CuTe DSL one from 10.0 and the Triton one below; DeepGEMM's logits are its sm100 kernel on 10.x and its sm90
    one on 9.x; the latent row's format is the cache dtype's."""
    if capability[0] not in (9, 10):
        raise ValueError(f"the indexer's kernels run on compute capability 9.x or 10.x ({capability})")
    if kv_cache_dtype not in CACHE_FORMATS:
        raise ValueError(f"no latent row for the cache dtype {kv_cache_dtype!r} ({sorted(CACHE_FORMATS)})")
    fmt, tile = CACHE_FORMATS[kv_cache_dtype]
    return {
        "IndexerKey": dict(D=index_dim, R=rope, EPS=index_eps),
        "IndexerQuery": dict(H=index_heads, D=index_dim, R=rope, ROUTINE="cutedsl" if capability >= (10, 0) else "triton"),
        "MqaLogits": dict(N=keys, H=index_heads, D=index_dim, ARCHITECTURE="blackwell" if capability[0] == 10 else "hopper"),
        "LatentRow": dict(KVL=kv_latent, R=rope, EPS=eps, FORMAT=fmt, TILE=tile),
        "MlaQuery": dict(H=heads, NOPE=kv_latent, R=rope, SCALE=q_scale),
    }
