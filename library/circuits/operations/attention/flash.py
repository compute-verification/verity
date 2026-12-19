"""Flash attention of one query token: FlashAttention-2 and -3's online softmax over key tiles, one query row per head.

    FlashAttention_v1{keys, heads, kv_heads, width, tile, step, routine, masked_from, softcap, split, lse, scale}
        (q: heads x width, k, v: keys x kv_heads x width bf16[, softcap: f32, scale: f32])
        -> heads x width bf16, and with lse heads f32

Head h reads KV head h // (heads / kv_heads). A head's row is `FlashAttentionRow_v1`: the ceil(keys / tile) key tiles visited last
to first, each one `FlashAttentionTile_v1`, then ``bf16(o * inverse((l0 + l2) + (l1 + l3)))``. ``split`` (splits, tiles each)
runs each split's tiles to `FlashAttentionSplitEnd_v1` and merges them with `FlashAttentionCombine_v1`. ``lse`` (fa3) also
returns each row's log-sum-exp. The static ``scale`` is the launch's softmax scale, folded in, with split or lse (the kernels'
split and lse forms fold it); without them it is None and the kernel's ``softmax_scale * log2 e`` word is the port
``scale``; with ``softcap`` the scores are ``tanh(s * softcap)`` first and the port is ``cap * log2 e``.

``step`` is the k16 tensor-core step (`INSTRUCTIONS`); ``routine`` the kernel (`ROUTINES`): its epilogue inverse and its
running-max guard. Tiles at or above ``masked_from`` (and a row's first) run ``Check_inf``; under fa2 an unchecked tile rescales
by the running max as it is, under fa3 it also scales the scores by it. `launch` binds the statics from a launch; the reference
is `flash_reference`.

    MergeAttentionStates_v1{heads, width}
        (prefix: heads x width bf16, prefix_lse: heads f32, suffix, suffix_lse) -> heads x width bf16

merges two partial attentions of each head by their lse (vLLM's `merge_attn_states`, IEEE without flush to zero).

    LutAttention_v1{width, keys, scale}
        (q: width bf16, k, v: keys x width s8, k_scale: f32, v_scales, v_first: width f32) -> width bf16

is one query row over int8 codes with an integer LUT softmax (`LutAttentionScale_v1`, `LutAttentionSoftmax_v1`,
`LutAttentionOutput_v1`), key 0 its own sink; ``scale`` is the softmax scale, folded in as an f64 word.

    FlashAttentionHead_v1{keys, width, tile, split}
        (q, k, v: keys x width bf16) -> (o: keys x width bf16, lse: keys f32)

is one head's causal attention without flush to zero, as a training step's forward runs it (its section below); its
backward is `flash_backward`."""
from __future__ import annotations

import numpy as np

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, SpecializedDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import s8 as S8
from verity.circuits.ops import scalar as WS
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import F32ToBf16Rn, const
from verity.circuits.refs import Coll, Explicit, array_of, broadcast, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.attention import sparse_mla as SM
from operations.attention.sparse_mla import f32_bits, fa3_steps, lse_scale_bits, scale_log2_bits
from operations.math import float as MF
from operations.math import int as MI
from operations.math import libdevice as LD
from operations.quant.quantize import Quantize
from operations.replay import replayed

__all__ = ["HEAD_SPLITS", "INSTRUCTIONS", "ROUTINES", "FlashAttention", "FlashAttentionCombine", "FlashAttentionHead",
           "FlashAttentionHeadCombine", "FlashAttentionHeadRow", "FlashAttentionHeadSplit", "FlashAttentionHeadTile",
           "FlashAttentionExponent", "FlashAttentionExponentShared", "FlashAttentionInverse", "FlashAttentionOutput",
           "FlashAttentionOutputShared", "FlashAttentionRow", "FlashAttentionSplitEnd", "FlashAttentionStep",
           "FlashAttentionStepShared", "FlashAttentionTile", "LutAttention", "LutAttentionOutput", "LutAttentionScale",
           "LutAttentionSoftmax", "MergeAttentionStates", "MergeAttentionStatesRow",
           "head_launch", "head_scale", "launch", "minus", "word", "zeros32"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
A16 = Array(16, BF16)

FlashAttentionInverse = definition("FlashAttentionInverse", 1, BA.fa3_inv_sum, (("sum", F32),), F32,
                                   doc="FA3's Softmax::finalize: (sum == 0 || sum != sum) ? 0 : MUFU.RCP(sum)")

#: the k16 tensor-core step of each step
INSTRUCTIONS = {"ampere_mma": BG.AmpereBF16TcDot16, "hopper_wgmma": BG.HopperBF16WgmmaDot16}
#: each kernel's epilogue inverse of the row sum
ROUTINES = {"fa2": BA.Fa2InvSum, "fa3": FlashAttentionInverse}


def _bits(B):
    """The zero bit, called once per body, and zeros of any type over it."""
    zero = B.call(BL.constant(0)).refs[0]
    return lambda t: Coll(t, broadcast(*zero, t.leaves))


POS_INF, NEG_INF, ONE = 0x7F800000, 0xFF800000, 0x3F800000


def word(B, bits: int, width: int = 32):
    """The constant ``bits``, a Call of its Boolean Definition."""
    return B.call(boolean_version(const(width, bits)))


def transpose_tile(vblk: Coll, D: int) -> Coll:
    """``vblk`` (16 keys x D bf16) as D columns of 16 keys."""
    return Coll(Array(D, A16), concat([strided_view(vblk, 16 * d, 16, 16 * D, 1, 256) for d in range(D)]))


# --- one k16 step, cut at the operand a row of steps shares ------------------------------------------------------------------

def _step_signature(S):
    return (((("a", Array(S.width, BF16)), ("b", A16)) + ((("acc", F32),) if S.accumulate else ())), F32)


def _step(S):
    if not 1 <= S.width <= 16 or S.step not in INSTRUCTIONS:
        raise ValueError(f"FlashAttentionStep: width {S.width} outside 1..16 or no step {S.step!r} ({sorted(INSTRUCTIONS)})")
    pad, zero = [const_bits(0, 16)] * (16 - S.width), const_bits(0, 32)
    dot = INSTRUCTIONS[S.step]
    dot = dot.defn.build if isinstance(dot, SpecializedDefinition) else dot.build

    def build(C, *els):
        a, b = els[:S.width], els[S.width:S.width + 16]
        return dot(C, els[S.width + 16] if S.accumulate else zero, *a, *pad, *b)
    return build


FlashAttentionStepShared, FlashAttentionStep = EW.shared_specialized(
    ("FlashAttentionStepShared", "FlashAttentionStep"), 1, ("step", "width", "accumulate"), _step, _step_signature, 0,
    ("the gates of the k16 step DOT(acc, a ++ 0^(16 - width), b) that read only a, once per row of steps sharing a",
     "the k16 step DOT(acc, a ++ 0^(16 - width), b) from a's own gates (acc = +0 unless accumulate)"))


def _step_row(B, step: str, a: Coll, bs: Coll, acc: Coll | None, axis: int = 0) -> Coll:
    S = {"step": step, "width": a.type.n, "accumulate": acc is not None}
    own = B.call(bind(FlashAttentionStepShared, **S), a)
    if acc is None:
        return B.batch(bind(FlashAttentionStep, **S), a, bs, own, axes=(None, axis, None))
    return B.batch(bind(FlashAttentionStep, **S), a, bs, acc, own, axes=(None, axis, 0, None))


# --- the rows of a tile that share an operand, beside `sparse_mla`'s (its rescales, and its exponent at a folded scale) -------

FlashAttentionExponentShared, FlashAttentionExponent = EW.shared_operand(
    ("FlashAttentionExponentShared", "FlashAttentionExponent"), 1, BA.F32FmaSubFtz.build,
    (("score", F32), ("scale_and_maximum", Array(2, F32))), F32, 1,
    ("the gates of FFMA.FTZ(score, scale, -maximum) that read only (scale, maximum), once per row",
     "FFMA.FTZ(score, scale, -maximum) from (scale, maximum)'s own gates"))
FlashAttentionOutputShared, FlashAttentionOutput = EW.shared_operand(
    ("FlashAttentionOutputShared", "FlashAttentionOutput"), 1,
    lambda C, x, inverse: BG.F2fpBf16.build(C, BA.F32MulFtz.build(C, x, inverse)), (("x", F32), ("inverse", F32)), BF16, 1,
    ("the gates of bf16(FMUL.FTZ(x, inverse)) that read only the inverse, once per row",
     "bf16(FMUL.FTZ(x, inverse)) from the inverse's own gates"))


def _scale_row(B, xs: Coll, s: Coll, bf16: bool = False) -> Coll:
    shared, element = (FlashAttentionOutputShared, FlashAttentionOutput) if bf16 else (SM.SparseMlaAttentionRescaleShared,
                                                                                         SM.SparseMlaAttentionRescale)
    return B.batch(element, xs, s, B.call(shared, s), axes=(0, None, None))


# --- one key tile ----------------------------------------------------------------------------------------------------------------

def _lane(c: int) -> int:
    """The accumulator lane of score column c: thread (c % 8) / 2's of the quad."""
    return (c % 8) // 2


def _tile_signature(S):
    if S.tile % 16 or S.width % 16 or not 1 <= S.visible <= S.tile:
        raise ValueError(f"FlashAttentionTile: tile {S.tile} and width {S.width} are multiples of 16, 1 <= visible "
                         f"{S.visible} <= tile")
    if S.first and not S.checked:
        raise ValueError("FlashAttentionTile: a row's first tile runs Check_inf")
    if S.routine not in ROUTINES or (S.softcap and S.routine != "fa2"):
        raise ValueError(f"FlashAttentionTile: no routine {S.routine!r}{' with softcap' if S.softcap else ''}")
    if S.softcap and S.scale is not None:
        raise ValueError("FlashAttentionTile: with softcap the scale is a port (scale=None)")
    D, BN = S.width, S.tile
    words = (("softcap", F32), ("scale", F32)) if S.softcap else (("scale", F32),) if S.scale is None else ()
    return ((("q", Array(D, BF16)), ("k", Array(BN, Array(D, BF16))), ("v", Array(BN, Array(D, BF16))), ("m_prev", F32),
             ("l_prev", Array(4, F32)), ("o_prev", Array(D, F32))) + words, Tuple(F32, Array(4, F32), Array(D, F32)))


def _tile(B, S, q, k, v, m_prev, l_prev, o_prev, *words):
    """One tile's scores, running max, rescale, P = ex2(s * scale - max * scale), lane sums and o = o * rescale + P V."""
    if S.softcap:
        return _softcap_tile(B, S, q, k, v, m_prev, l_prev, o_prev, *words)
    D, NVIS, FIRST, check = S.width, S.visible, S.first, S.checked
    guard_max = check or S.routine == "fa2"
    K = None if words else scale_log2_bits(S.scale)
    zeros = _bits(B)
    kq = k[0:NVIS].reshape(Array(NVIS, Array(D // 16, A16)))
    acc = None
    for t in range(D // 16):
        acc = _step_row(B, S.step, q[16 * t:16 * t + 16], kq.take(1, t), acc)
    s = list(acc)
    bmax = s[0]
    for j in range(1, NVIS):
        bmax = B.call(BA.F32Max, bmax, s[j])
    m_new = bmax if FIRST else B.call(BA.F32Max, m_prev, bmax)
    m_use = B.call(BA.GuardNegInfZero, m_new) if check or guard_max else m_new

    def by_scale(x):
        if K is None:
            return B.call(BA.F32MulFtz, x, words[0])
        return B.call(bind(MF.MulConstantF32, constant=K, flush_to_zero=True), x)
    rescale = None
    if not FIRST:
        rescale = B.call(BM.MufuEx2Ftz, by_scale(B.call(BA.F32SubFtz, m_prev, m_use if check else m_new)))
    max_scaled = by_scale(m_use if guard_max else m_new)
    if K is None:
        bc = Coll(Array(2, F32), concat([words[0].refs, max_scaled.refs]))
        args = B.batch(FlashAttentionExponent, acc, bc, B.call(FlashAttentionExponentShared, bc), axes=(0, None, None))
    else:
        sub, own = bind(SM.SparseMlaAttentionExponent, constant=K), bind(SM.SparseMlaAttentionExponentShared, constant=K)
        args = B.batch(sub, acc, max_scaled, B.call(own, max_scaled), axes=(0, None, None))
    p = list(B.batch(BM.MufuEx2Ftz, args, axes=(0,)))
    cols = [[j for j in range(NVIS) if _lane(j) == ln] for ln in range(4)]
    lanes = [p[cs[0]] if cs else zeros(F32) for cs in cols]
    if not FIRST:
        lanes = list(B.batch(SM.SparseMlaAttentionLaneRescale, rescale, l_prev, array_of(lanes),
                             B.call(SM.SparseMlaAttentionLaneRescaleShared, rescale), axes=(None, 0, 0, None)))
    for ln, cs in enumerate(cols):
        for j in cs[1:]:
            lanes[ln] = B.call(BA.F32AddFtz, lanes[ln], p[j])
    pb = [B.call(BG.F2fpBf16, x) for x in p]
    o = None if FIRST else _scale_row(B, o_prev, rescale)
    for k0 in range(0, min(S.tile, NVIS), 16):
        nv = min(16, NVIS - k0)
        prow = Coll(Array(nv, BF16), concat([pb[k0 + j].refs for j in range(nv)]))
        o = _step_row(B, S.step, prow, transpose_tile(v[k0:k0 + 16], D), o)
    return tuple_of(m_new, array_of(lanes), o)


def _softcap_tile(B, S, q, k, v, m_prev, l_prev, o_prev, softcap, scale):
    """The tile with the scores capped, ``tanh(dot(q, k) * softcap)`` (MUFU.TANH), each score its own whole dot."""
    D, NVIS, FIRST, check = S.width, S.visible, S.first, S.checked
    DOT = INSTRUCTIONS[S.step]
    zeros = _bits(B)
    dot = bind(BG.DotBf16, K=D, DOT=DOT)
    s = [B.call(BM.MufuTanh, B.call(BA.F32MulFtz, B.call(dot, q, k[j]), softcap)) for j in range(NVIS)]
    bmax = s[0]
    for j in range(1, NVIS):
        bmax = B.call(BA.F32Max, bmax, s[j])
    m_new = bmax if FIRST else B.call(BA.F32Max, m_prev, bmax)
    m_use = B.call(BA.GuardNegInfZero, m_new)
    if not FIRST:
        rescale = B.call(BM.MufuEx2Ftz, B.call(BA.F32MulFtz, B.call(BA.F32SubFtz, m_prev, m_use if check else m_new), scale))
    max_scaled = B.call(BA.F32MulFtz, m_use, scale)
    p = [B.call(BM.MufuEx2Ftz, B.call(BA.F32FmaSubFtz, s[j], scale, max_scaled)) for j in range(NVIS)]
    lanes = []
    for ln in range(4):
        cols = [j for j in range(NVIS) if _lane(j) == ln]
        acc = p[cols[0]] if cols else zeros(F32)
        if not FIRST:
            acc = B.call(BA.F32FmaFtz, rescale, l_prev[ln], acc)
        for j in cols[1:]:
            acc = B.call(BA.F32AddFtz, acc, p[j])
        lanes.append(acc)
    pb = [B.call(BG.F2fpBf16, x) for x in p]
    zero16 = zeros(BF16)
    o = [zeros(F32) for _ in range(D)] if FIRST else [B.call(BA.F32MulFtz, o_prev[d], rescale) for d in range(D)]
    for k0 in range(0, min(S.tile, NVIS), 16):
        prow = Coll(A16, concat([(pb[k0 + j] if k0 + j < NVIS else zero16).refs for j in range(16)]))
        o = list(B.batch(DOT, array_of(o), prow, transpose_tile(v[k0:k0 + 16], D), axes=(0, None, 0)))
    return tuple_of(m_new, array_of(lanes), array_of(o))


FlashAttentionTile = CompositeDefinition(
    "FlashAttentionTile", 1, ("width", "visible", "first", "tile", "step", "routine", "checked", "softcap", "scale"),
    _tile_signature, _tile, doc=_tile.__doc__, conformance="exact-model-tested")


# --- a split's end and the combine of a row's splits ----------------------------------------------------------------------------

LN2, LOG2E = 0x3F317218, 0x3FB8AA3B
#: the FA3 combine's warp lanes; the FA2 combine's threads per block
LANES, THREADS = 32, 128


def _flat(name: str, statics: tuple, signature, body) -> CompositeDefinition:
    """``body`` traced as one circuit per binding."""
    inner = CompositeDefinition(name, 1, statics, signature, body, doc=body.__doc__ or "", register=False)
    return EW.specialized(name, 1, statics, replayed(inner, statics, signature), signature, doc=body.__doc__ or "")


def _end_signature(S):
    if S.routine not in ROUTINES:
        raise ValueError(f"FlashAttentionSplitEnd: no routine {S.routine!r}")
    return (("m", F32), ("l", Array(4, F32)), ("o", Array(S.width, F32))), Tuple(Array(S.width, F32), F32)


def _end(B, S, m, l, o):
    """sum = (l0 + l2) + (l1 + l3); (o * inverse(sum), sum != 0 ? fma(m, c, lg2(sum) * ln 2) : -inf), c the softmax scale
    under fa2 and its log2 e multiple times ln 2 under fa3, each an f32 word folded in."""
    st = fa3_steps(B)
    tot = st.add(st.add(l[0], l[2]), st.add(l[1], l[3]))
    part = B.batch(st.defs["mul"], o, B.call(ROUTINES[S.routine], tot), axes=(0, None))
    c = st.word(f32_bits(S.scale) if S.routine == "fa2" else lse_scale_bits(S.scale))
    lse = st.sel(st.nez(tot), st.fma(m, c, st.mul(st.lg2(tot), st.word(LN2))), st.word(NEG_INF))
    return tuple_of(part, lse)


FlashAttentionSplitEnd = _flat("FlashAttentionSplitEnd", ("width", "routine", "scale"), _end_signature, _end)


def _fa2_geometry(splits: int, D: int) -> tuple[int, int]:
    """(lanes per row, splits per lane) of FA2's combine: kBlockM 4, 8 or 16 rows by D, kMaxSplits the power of two >= splits."""
    rows = 4 if D % 128 == 0 else 8 if D % 64 == 0 else 16
    most = max(2, 1 << (splits - 1).bit_length())
    return min(THREADS // rows, most), -(-(most * rows) // THREADS)


def _lane_tree(op, lanes: list, keys: list):
    """Lane 0's value after the butterfly of ``op`` over ``lanes``, each distinct (own, partner) pair once."""
    memo: dict = {}
    off = len(lanes) // 2
    while off:
        nxt, nk = [], []
        for i in range(off):
            key = (keys[i], keys[i + off])
            if key not in memo:
                memo[key] = op(lanes[i], lanes[i + off])
            nxt.append(memo[key])
            nk.append(key)
        lanes, keys, off = nxt, nk, off // 2
    return lanes[0]


def _combine_signature(S):
    if S.routine == "fa2" and (S.lse or not 2 <= S.splits <= 128) or S.routine == "fa3" and not 1 <= S.splits <= LANES:
        raise ValueError(f"FlashAttentionCombine: {S.splits} splits under {S.routine!r}{' with lse' if S.lse else ''}")
    out = Array(S.width, BF16)
    return ((("lse", Array(S.splits, F32)), ("o", Array(S.splits, Array(S.width, F32)))), Tuple(out, F32) if S.lse else out)


def _combine(B, S, lse, o):
    """fa2 (`combine_attn_seqk_parallel`): each lane's max and sum of ex2((lse - max) log2 e) over its splits, the butterflies,
    logsum = sum != 0 ? fma(lg2(sum), ln 2, max) : +inf, then acc = fma(ex2((lse_s - logsum) log2 e), o_s, acc) in order.
    fa3 (`FlashAttnFwdCombine`): the warp max over 32 lanes, the scales, the butterfly sum, weights scale * inverse(sum), acc =
    w > 0 ? fma(w, o_s, acc) : acc; with lse also fma(lg2(sum), ln 2, the unguarded max), its NaN the GPU's. Then bf16(acc)."""
    st, NS, D = fa3_steps(B), S.splits, S.width
    log2e, zero, pad = st.word(LOG2E), st.word(0), st.word(NEG_INF)
    if S.routine == "fa3":
        vals, keys = [lse[i] for i in range(NS)] + [pad] * (LANES - NS), list(range(NS)) + ["pad"] * (LANES - NS)
        mx = _lane_tree(st.max, vals, keys)
        cur = st.guard(mx)
        scale = [st.ex2(st.mul(st.sub(lse[i], cur), log2e)) for i in range(NS)]
        pad_scale = st.add(zero, st.ex2(st.mul(st.sub(pad, cur), log2e))) if NS < LANES else None
        tot = _lane_tree(st.add, [st.add(zero, s) for s in scale] + [pad_scale] * (LANES - NS), keys)
        inv = B.call(ROUTINES["fa3"], tot)
        acc = array_of([zero] * D)
        for s in range(NS):
            w = st.mul(scale[s], inv)
            acc = B.batch(st.defs["sel"], st.gtz(w), B.batch(st.defs["fma"], w, o[s], acc, axes=(None, 0, 0)), acc,
                          axes=(None, 0, 0))
        out = B.batch(st.defs["cvt"], acc, axes=(0,))
        return tuple_of(out, B.call(BA.F32FmaFtzV4, st.lg2(tot), st.word(LN2), mx)) if S.lse else out
    R, L = _fa2_geometry(NS, D)
    keys = [tuple(i if i < NS else "pad" for i in range(t, L * R, R)) for t in range(R)]
    word = {i: (pad if i == "pad" else lse[i]) for k in keys for i in k}

    def lanes(op, of):
        memo: dict = {}
        for k in keys:
            if k not in memo:
                acc = of[k[0]]
                for i in k[1:]:
                    acc = op(acc, of[i])
                memo[k] = acc
        return [memo[k] for k in keys]
    cur = st.guard(_lane_tree(st.max, lanes(st.max, word), keys))
    scaled = {i: st.ex2(st.mul(st.sub(w, cur), log2e)) for i, w in word.items()}
    tot = _lane_tree(st.add, lanes(st.add, scaled), keys)
    logsum = st.sel(st.nez(tot), st.fma(st.lg2(tot), st.word(LN2), cur), st.word(POS_INF))
    acc = array_of([zero] * D)
    for s in range(NS):
        w = st.ex2(st.mul(st.sub(lse[s], logsum), log2e))
        acc = B.batch(st.defs["fma"], w, o[s], acc, axes=(None, 0, 0))
    return B.batch(st.defs["cvt"], acc, axes=(0,))


FlashAttentionCombine = _flat("FlashAttentionCombine", ("splits", "width", "routine", "lse"), _combine_signature, _combine)


# --- one query row of one head ---------------------------------------------------------------------------------------------

def _words(S) -> tuple:
    if S.scale is not None:
        return ()
    return (("softcap", F32), ("scale", F32)) if S.softcap else (("scale", F32),)


def _ranges(S) -> list[tuple[int, int]]:
    """Each split's [first, last) tiles in split order (fa2: an empty split's first >= last); one range unsplit."""
    nb = -(-S.keys // S.tile)
    if S.split is None:
        return [(0, nb)]
    splits, per = S.split
    if per < 1 or -(-nb // per) > splits or (S.routine == "fa2" and per != -(-nb // splits)):
        raise ValueError(f"FlashAttentionRow: split {S.split} (splits, tiles each) does not cut {nb} tiles")
    if S.routine == "fa3":
        if -(-nb // per) != splits:
            raise ValueError(f"FlashAttentionRow: {splits} splits of {per} tiles leave a split of {nb} tiles empty")
        return [(b0, min(b0 + per, nb)) for b0 in range(0, nb, per)]
    return [(s * per, min((s + 1) * per, nb)) for s in range(splits)]


def _row_signature(S):
    nb = -(-S.keys // S.tile)
    if not 0 <= S.masked_from <= nb - 1:
        raise ValueError(f"FlashAttentionRow: masked_from {S.masked_from} outside tiles 0..{nb - 1}")
    if S.lse and (S.routine != "fa3" or S.softcap):
        raise ValueError("FlashAttentionRow: the lse is fa3's, without softcap")
    if S.split is not None and S.softcap:
        raise ValueError("FlashAttentionRow: no split with softcap")
    if (S.scale is None) != (S.split is None and not S.lse):
        raise ValueError("FlashAttentionRow: the scale is a static (the softmax scale) exactly with split or lse, as the "
                         "kernels' split and lse forms fold it; else the scale words are ports (scale=None)")
    _ranges(S)
    D = S.width
    out = Array(D, BF16)
    return ((("q", Array(D, BF16)), ("k", Array(S.keys, Array(D, BF16))), ("v", Array(S.keys, Array(D, BF16)))) + _words(S),
            Tuple(out, F32) if S.lse else out)


def _row(B, S, q, k, v, *words):
    """Each split's tiles last to first (its first visited tile, and tiles from ``masked_from``, checked); unsplit and without
    lse, bf16(o * inverse((l0 + l2) + (l1 + l3))); else each split's `FlashAttentionSplitEnd_v1` and, split,
    `FlashAttentionCombine_v1` (fa2: an empty split's lse -inf and o 0)."""
    T, D, BN = S.keys, S.width, S.tile
    zeros = _bits(B)
    tile_words = words
    ends, parts = [], []
    for b0, b1 in _ranges(S):
        if b0 >= b1:
            ends.append(_word(B, NEG_INF))
            parts.append(zeros(Array(D, F32)))
            continue
        for b in range(b1 - 1, b0 - 1, -1):
            lo, hi = b * BN, min(T, (b + 1) * BN)
            kb, vb = k[lo:hi], v[lo:hi]
            if hi - lo < BN:
                pad = zeros(Array(BN - hi + lo, Array(D, BF16))).refs
                kb = Coll(Array(BN, Array(D, BF16)), concat([kb.refs, pad]))
                vb = Coll(Array(BN, Array(D, BF16)), concat([vb.refs, pad]))
            first = b == b1 - 1
            tile = bind(FlashAttentionTile, width=D, visible=hi - lo, first=first, tile=BN, step=S.step,
                        routine=S.routine, checked=first or b >= S.masked_from, softcap=S.softcap, scale=S.scale)
            if first:
                m, l, o = zeros(F32), zeros(Array(4, F32)), zeros(Array(D, F32))
            st = B.call(tile, q, kb, vb, m, l, o, *tile_words)
            m, l, o = st[0], st[1], st[2]
        if S.split is None and not S.lse:
            total = B.call(BA.F32AddFtz, B.call(BA.F32AddFtz, l[0], l[2]), B.call(BA.F32AddFtz, l[1], l[3]))
            inverse = B.call(ROUTINES[S.routine], total)
            if S.softcap:
                return B.batch(BG.F2fpBf16, B.batch(BA.F32MulFtz, o, inverse, axes=(0, None)), axes=(0,))
            return _scale_row(B, o, inverse, bf16=True)
        end = B.call(bind(FlashAttentionSplitEnd, width=D, routine=S.routine, scale=S.scale), m, l, o)
        parts.append(end[0])
        ends.append(end[1])
    if S.split is None:
        return tuple_of(B.batch(BG.F2fpBf16, parts[0], axes=(0,)), ends[0])
    combine = bind(FlashAttentionCombine, splits=len(parts), width=D, routine=S.routine, lse=S.lse)
    return B.call(combine, array_of(ends), array_of(parts))


_ROW = ("keys", "width", "tile", "step", "routine", "masked_from", "softcap", "split", "lse", "scale")
FlashAttentionRow = CompositeDefinition("FlashAttentionRow", 1, _ROW, _row_signature, _row, doc=_row.__doc__,
                                        conformance="exact-model-tested")


# --- the operation ---------------------------------------------------------------------------------------------------------

def _signature(S):
    if S.heads % S.kv_heads:
        raise ValueError(f"FlashAttention: kv_heads {S.kv_heads} does not divide heads {S.heads}")
    _row_signature(S)
    D = S.width
    out = Array(S.heads, Array(D, BF16))
    return ((("q", Array(S.heads, Array(D, BF16))), ("k", Array(S.keys, Array(S.kv_heads, Array(D, BF16)))),
             ("v", Array(S.keys, Array(S.kv_heads, Array(D, BF16))))) + _words(S), Tuple(out, Array(S.heads, F32)) if S.lse else out)


def _body(B, S, q, k, v, *words):
    """Head h is `FlashAttentionRow_v1` over KV head h // (heads / kv_heads); every row reads the same words."""
    T, KVH, D = S.keys, S.kv_heads, S.width
    G, W = S.heads // KVH, 16 * D
    row = bind(FlashAttentionRow, **{n: getattr(S, n) for n in _ROW})
    outs = []
    for g in range(KVH):
        kg = Coll(Array(T, Array(D, BF16)), strided_view(k, g * W, W, KVH * W, 1, T * W))
        vg = Coll(Array(T, Array(D, BF16)), strided_view(v, g * W, W, KVH * W, 1, T * W))
        if S.lse:
            outs.extend(B.call(row, q[h], kg, vg, *words) for h in range(g * G, (g + 1) * G))
        else:
            outs.append(B.batch(row, q[g * G:(g + 1) * G], kg, vg, *words, axes=(0, None, None) + (None,) * len(words)))
    if not S.lse:
        return Coll(Array(S.heads, Array(D, BF16)), concat([x.refs for x in outs]))
    return tuple_of(Coll(Array(S.heads, Array(D, BF16)), concat([x[0].refs for x in outs])),
                    Coll(Array(S.heads, F32), concat([x[1].refs for x in outs])))


FlashAttention = CompositeDefinition("FlashAttention", 1, ("keys", "heads", "kv_heads") + _ROW[1:], _signature, _body,
                                     doc=_body.__doc__, conformance="exact-model-tested")


# --- the launch rule ---------------------------------------------------------------------------------------------------------

#: FA2's splitkv tile height
FA2_TILE_ROWS = 64


def _fa3_tile(D: int, queries: int, group: int) -> tuple[int, int]:
    """FA3's (kBlockM, kBlockN) at head size D (`tile_size_fwd_sm90`, causal, paged without TMA)."""
    one = D in (64, 128) and queries * group <= 64
    if D <= 64:
        return (64, 192) if one else (192, 128)
    if D <= 96:
        return 192, 128
    if D <= 128:
        return (64 if one else 128), 128
    if D == 256:
        return 128, 80
    raise ValueError(f"FA3 head size {D}: no tile rule")


def launch(architecture: str, keys: int, heads: int, kv_heads: int, width: int, row: int = 0, queries: int = 1,
           causal: bool = True, softcap: bool = False, split: tuple[int, int] | None = None, lse: bool = False,
           scale: float | None = None) -> dict:
    """The statics of query row ``row`` of a sequence of ``queries`` query rows over ``keys`` keys: FA3 on sm90, FA2 on the
    mma.sync of sm80 or, on sm120, its Hopper BF16 pipeline (FA2's one-split align kernel, tile 128 at head size <= 64 else 64;
    split, its split-KV kernel, tile 256, 128 or 64). ``split`` is (the splits combined, the tiles each) as the launch's split
    count gives them; ``lse`` asks for FA3's lse beside the output; ``scale`` is the launch's softmax scale, read only with
    split or lse."""
    if not 0 <= row < queries <= keys:
        raise ValueError(f"row {row} of {queries} query rows over {keys} keys")
    if (split is not None or lse) and scale is None:
        raise ValueError("a split or lse launch folds its softmax scale: give scale")
    statics = dict(keys=keys - queries + row + 1, heads=heads, kv_heads=kv_heads, width=width, softcap=softcap,
                   split=split, lse=lse, scale=scale if split is not None or lse else None)
    if architecture == "sm90":
        group = heads // kv_heads
        tile_rows, tile = _fa3_tile(width, queries, group)
        if tile_rows % group:
            raise ValueError(f"FA3: {group} query heads per KV head do not divide the tile's {tile_rows} rows")
        T = statics["keys"]
        first_row = (row * group // tile_rows) * tile_rows // group
        return dict(statics, tile=tile, step="hopper_wgmma", routine="fa3", masked_from=(first_row + T - 1 - row) // tile)
    if architecture not in ("sm80", "sm120"):
        raise ValueError(f"no flash attention rule on {architecture!r}")
    tile = (128 if width <= 64 else 64) if split is None else (256 if width <= 64 else 128 if width <= 128 else 64)
    nb = -(-keys // tile)
    if causal:
        top = min(nb, -(-((row // FA2_TILE_ROWS + 1) * FA2_TILE_ROWS + keys - queries) // tile))
        masked_from = max(0, top - (-(-FA2_TILE_ROWS // tile) + 1))
    elif queries == 1:
        masked_from = nb - 1
    else:
        raise ValueError(f"FA2: a non-causal launch has one query row, not {queries}")
    return dict(statics, tile=tile, step="ampere_mma" if architecture == "sm80" else "hopper_wgmma", routine="fa2",
                masked_from=masked_from)


# --- merging two partial attentions by their lse ---------------------------------------------------------------------------------

def _merge_row_signature(S):
    if S.width < 8 or S.width % 8:
        raise ValueError(f"MergeAttentionStatesRow: width {S.width} is a positive multiple of 8 (one 128-bit pack)")
    return ((("prefix", Array(S.width, BF16)), ("prefix_lse", F32), ("suffix", Array(S.width, BF16)),
             ("suffix_lse", F32)), Array(S.width, BF16))


def _merge_row(B, S, p, p_lse, s, s_lse):
    """lse words of infinite magnitude to -inf, m = fmaxf; the prefix where |m| is infinite, else
    bf16(fma(p, p_se / tot, s * (s_se / tot))), p_se = expf(p_lse - m), s_se likewise, tot = p_se + s_se."""
    sub, expf = bind(MF.SubtractF32, nan="gpu"), bind(LD.ExpF32, routine="cuda_expf")
    inf, ninf = _word(B, POS_INF), _word(B, NEG_INF)

    def finite_or_neg_inf(x):
        return B.call(SC.SelectF32, B.call(SC.F32Eq, B.call(SC.F32Fabs, x), inf), ninf, x)

    pl, sl = finite_or_neg_inf(p_lse), finite_or_neg_inf(s_lse)
    m = B.call(SC.F32Fmaxf, pl, sl)
    empty = B.call(SC.F32Eq, B.call(SC.F32Fabs, m), inf)
    p_se, s_se = B.call(expf, B.call(sub, pl, m)), B.call(expf, B.call(sub, sl, m))
    tot = B.call(EW.F32AddV4, p_se, s_se)
    ps, ss = B.call(EW.F32DivV4, p_se, tot), B.call(EW.F32DivV4, s_se, tot)
    s_term = B.batch(EW.F32MulV4, B.batch(SC.Bf16ToF32, s, axes=(0,)), ss, axes=(0, None))
    merged = B.batch(EW.F32FmaV4, B.batch(SC.Bf16ToF32, p, axes=(0,)), ps, s_term, axes=(0, None, 0))
    return B.batch(SC.SelectBf16, empty, p, B.batch(BG.F2fpBf16, merged, axes=(0,)), axes=(None, 0, 0))


def _word(B, value: int) -> Coll:
    bits = {b: B.call(BL.constant(b)).refs[0] for b in {(value >> i) & 1 for i in range(32)}}
    return Coll(F32, Explicit(tuple(bits[(value >> i) & 1] for i in range(32))))


MergeAttentionStatesRow = CompositeDefinition("MergeAttentionStatesRow", 1, ("width",), _merge_row_signature, _merge_row,
                                              doc=_merge_row.__doc__, conformance="exact-model-tested")


def _merge_signature(S):
    if S.heads < 1:
        raise ValueError(f"MergeAttentionStates: {S.heads} heads")
    (p, pl, s, sl), ret = _merge_row_signature(S)
    return tuple((n, Array(S.heads, t)) for n, t in (p, pl, s, sl)), Array(S.heads, ret)


def _merge(B, S, p, p_lse, s, s_lse):
    """Each head is `MergeAttentionStatesRow_v1`."""
    return B.batch(bind(MergeAttentionStatesRow, width=S.width), p, p_lse, s, s_lse, axes=(0, 0, 0, 0))


MergeAttentionStates = CompositeDefinition("MergeAttentionStates", 1, ("heads", "width"), _merge_signature, _merge,
                                           doc=_merge.__doc__, conformance="exact-model-tested")


# --- attention with a LUT softmax over int8 codes ------------------------------------------------------------------------------

CODE = Array(8, BL.BIT)
F64 = Array(64, BL.BIT)
#: the largest code magnitude, and the s8 matmul's k step
TOP, S8_STEP = 127, 32


def _s8_matmul(depth: int, width: int, left: tuple[int, int] = (-TOP, TOP)):
    """The s8 matmul's plain arm, one fresh chain of ``depth``, its left operand's codes in ``left``."""
    return boolean_version(bind(S8.S8Matmul, **S8.SMOKE_PLAIN | {"K": depth, "L": depth, "N": width, "A": left}))


def _lut_scale(B, S, sq, sk):
    """A = min(rint(RN64(RN64(RN64(RN64(s_q s_k) scale) log2 e) 16) 2^32), 2^32 - 1), left to right; scale the softmax scale
    as an f64 word, folded in."""
    x = B.call(bind(MF.MulWideF32), sq, sk)
    for c in (S.scale, 1.4426950408889634, 16.0, 2.0 ** 32):
        x = B.call(bind(MF.MulF64), x, word(B, int(np.float64(c).view(np.uint64)), 64))
    return B.call(bind(MF.ConvertF64ToU32, routine="nearest_even_saturate"), x)


LutAttentionScale = CompositeDefinition("LutAttentionScale", 1, ("scale",), lambda S: ((("sq", F32), ("sk", F32)), F32),
                                        _lut_scale, doc=_lut_scale.__doc__, conformance="exact-model-tested")


def _lut_softmax(B, S, sc, a):
    """m = max scores, e_j = LUT[min(((m - s_j) A) >> 32, 255)], LUT[t] = rint(127 2^(-t/16)); L = sum e, r = RN32(1 / L),
    z = RN32(e_0 / L), P = (0, e_1, .., e_{keys-1}) as s8 codes (key 0 its own sink)."""
    sel, le, add, div = (boolean_version(d) for d in (WS.SelectI32, WS.I32Le, WS.I32Add, W.F32Div))
    sub, to_f32 = bind(MI.IntegerSubtract, width=32), bind(MI.SignedToF32, width=32)
    m = sc[0]
    for j in range(1, S.keys):
        m = B.call(sel, B.call(le, m, sc[j]), sc[j], m)
    e = [B.call(bind(LD.Exp2Table), B.call(bind(MI.TableIndex), B.call(sub, m, sc[j]), a)) for j in range(S.keys)]
    total = e[0]
    for j in range(1, S.keys):
        total = B.call(add, total, e[j])
    lf = B.call(to_f32, total)
    r = B.call(div, word(B, ONE), lf)
    z = B.call(div, lf if S.keys == 1 else B.call(to_f32, e[0]), lf)
    p = [word(B, 0, 8)] + [B.call(boolean_version(S8.S32LowByte), e[j]) for j in range(1, S.keys)]
    return tuple_of(Coll(Array(S.keys, CODE), concat([c.refs for c in p])), r, z)


LutAttentionSoftmax = CompositeDefinition(
    "LutAttentionSoftmax", 1, ("keys",), lambda S: ((("scores", Array(S.keys, F32)), ("a", F32)), Tuple(Array(S.keys, CODE), F32, F32)),
    _lut_softmax, doc=_lut_softmax.__doc__, conformance="exact-model-tested")


def _lut_output(B, S, y, r, z, v0, sv):
    """bf16(RN32(RN32(RN32(RN32(y) r) + RN32(z v0)) s_v))."""
    mul, add, narrow = (boolean_version(d) for d in (W.F32Mul, W.F32Add, F32ToBf16Rn))
    yr = B.call(mul, B.call(bind(MI.SignedToF32, width=32), y), r)
    return B.call(narrow, B.call(mul, B.call(add, yr, B.call(mul, z, v0)), sv))


LutAttentionOutput = CompositeDefinition(
    "LutAttentionOutput", 1, (), lambda S: ((("y", F32), ("r", F32), ("z", F32), ("v0", F32), ("sv", F32)), BF16), _lut_output,
    doc=_lut_output.__doc__, conformance="exact-model-tested")


def _lut_signature(S):
    if S.width < S8_STEP or S.width % S8_STEP or S.keys < 1:
        raise ValueError(f"LutAttention: width {S.width} a positive multiple of {S8_STEP}, keys {S.keys} >= 1")
    D, K = S.width, S.keys
    return ((("q", Array(D, BF16)), ("k", Array(K, Array(D, CODE))), ("k_scale", F32), ("v", Array(K, Array(D, CODE))),
             ("v_scales", Array(D, F32)), ("v_first", Array(D, F32))), Array(D, BF16))


def _lut_attention(B, S, q, kq, sk, vq, sv, v0):
    """Q' = the query quantised under its row's scale (`Quantize_v1`), the scores Q' . K' (s8 matmul), A (`LutAttentionScale_v1`),
    the softmax (`LutAttentionSoftmax_v1`), P . V' over the keys zero-padded to a multiple of 32, then `LutAttentionOutput_v1` per
    channel."""
    D, K = S.width, S.keys
    padded = -(-K // S8_STEP) * S8_STEP
    qq = B.call(bind(Quantize, width=D, group_size=D, format="int8", scaling="absmax", routine="int8_exact", scale_format="f32"), q)
    sc = B.call(_s8_matmul(D, K), qq[0], kq)
    soft = B.call(bind(LutAttentionSoftmax, keys=K), sc, B.call(bind(LutAttentionScale, scale=S.scale), qq[1][0], sk))
    zero = [word(B, 0, 8).refs] * (padded - K)
    p = Coll(Array(padded, CODE), concat([soft[0].refs] + zero))
    cols = [Coll(Array(K, CODE), concat([vq[j][c].refs for j in range(K)])) for c in range(D)]
    v = Coll(Array(D, Array(padded, CODE)), concat([x for c in cols for x in [c.refs] + zero]))
    y = B.call(_s8_matmul(padded, D, (0, TOP)), p, v)
    return B.batch(LutAttentionOutput, y, soft[1], soft[2], v0, sv, axes=(0, None, None, 0, 0))


LutAttention = CompositeDefinition("LutAttention", 1, ("width", "keys", "scale"), _lut_signature, _lut_attention,
                                   doc=_lut_attention.__doc__, conformance="exact-model-tested")


# --- a causal head without flush to zero (a training step's forward) ------------------------------------------------------
#
#     FlashAttentionHead_v1{keys, width, tile, split}   (q, k, v: keys x width bf16) -> (o: keys x width bf16, lse: keys f32)
#
# torch's FlashAttention-2 forward (`aten._scaled_dot_product_flash_attention`, causal, scale width^-0.5), built without fast math:
# every f32 operation without flush to zero, ``ex2.approx.f32`` (`Exp2F32_v1{ex2_approx}`), the combine's ``expf`` and ``logf``
# (`ExpF32_v1{cuda_expf}`, `LogF32_v1{cuda_logf}`) and MUFU.LG2 (`Log2F32_v1{special_function}`). Row r visits its key tiles from
# its diagonal one down (`FlashAttentionHeadTile_v1`, `FlashAttentionHeadRow_v1`), reading every key row of a visited tile (a
# masked key's V row meets P = +0); with ``split`` (4, 1) four splits of one tile each run to `FlashAttentionHeadSplit_v1` and
# merge in `FlashAttentionHeadCombine_v1`. The backward is `flash_backward`; `head_launch` binds the statics.

#: the split forward's splits, one key tile each
HEAD_SPLITS = 4


def _head_math():
    return (bind(LD.Exp2F32, routine="ex2_approx"), bind(LD.ExpF32, routine="cuda_expf"), bind(LD.LogF32, routine="cuda_logf"),
            bind(LD.Log2F32, routine="special_function"))


def head_scale(D: int) -> int:
    """float(D^-0.5), the softmax scale's f32 word."""
    return f32_bits(float(np.float32(D ** -0.5)))


def minus(B, a, b):
    """a - b: FADD of a and b negated."""
    return B.call(EW.F32AddV4, a, B.call(SC.F32Neg, b))


def zeros32(B, n: int, zero=None) -> Coll:
    z = zero if zero is not None else word(B, 0)
    return Coll(Array(n, F32), concat([z.refs] * n))


def _zero_or_nan(B, x):
    return B.call(SC.BitOr, B.call(SC.F32Eq, x, word(B, 0)), B.call(SC.BitNot, B.call(SC.F32Eq, x, x)))


def _multiple(name: str, n, multiple: int) -> str | None:
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < multiple or n % multiple):
        return f"{name} = {n!r}: a positive multiple of {multiple}"
    return None


def _head_refuse(b: dict) -> str | None:
    keys, tile, visible, tiles, split = (b.get(n) for n in ("keys", "tile", "visible", "tiles", "split"))
    for r in (_multiple("width", b.get("width"), 16), _multiple("tile", tile, 16)):
        if r:
            return r
    if visible is not None and tile is not None and not 1 <= visible <= tile:
        return f"visible = {visible}: a row's diagonal tile shows 1 to tile = {tile} keys"
    if split not in (None, (HEAD_SPLITS, 1)):
        return f"split = {split!r}: None or ({HEAD_SPLITS}, 1), four splits of one tile"
    if tiles is not None and not 1 <= tiles <= (HEAD_SPLITS if split else tiles):
        return f"tiles = {tiles}: a row visits 1 to {HEAD_SPLITS if split else 'any'} tiles"
    if keys is not None and tile is not None and (keys < tile or keys % tile):
        return f"keys = {keys}: whole tiles of {tile}"
    if split and keys is not None and tile is not None and keys != HEAD_SPLITS * tile:
        return f"keys = {keys}: the split head is {HEAD_SPLITS} splits of one tile of {tile}"
    return None


def _head_tile_signature(S):
    kv = Array(S.tile, Array(S.width, BF16))
    params = (("q", Array(S.width, BF16)), ("k", kv), ("v", kv))
    if not S.first:
        params += (("m_prev", F32), ("l_prev", Array(4, F32)), ("o_prev", Array(S.width, F32)))
    return params, Tuple(F32, Array(4, F32), Array(S.width, F32))


def _head_tile(B, S, q, k, v, m_prev=None, l_prev=None, o_prev=None):
    """A key tile of a query row: keys 0..visible-1 visible, the rest masked (-inf, and once in the max); P = ex2(s L - guard(m)
    L), L = D^-0.5 log2 e; lane j of four sums the probabilities of columns c with (c mod 8) div 2 = j in ascending c, past the
    first tile from fma(l, rescale, p); o += bf16(P) V over the tile's every key."""
    ex2 = _head_math()[0]
    D, BN, NVIS, first = S.width, S.tile, S.visible, S.first
    L = word(B, scale_log2_bits(D ** -0.5))
    dot = bind(BG.DotBf16, K=D, DOT=BG.HopperBF16WgmmaDot16)
    s = [B.call(dot, q, k[c]) for c in range(NVIS)]
    tmax = s[0]
    for c in range(1, NVIS):
        tmax = B.call(SC.F32Fmaxf, tmax, s[c])
    if NVIS < BN:
        tmax = B.call(SC.F32Fmaxf, tmax, word(B, NEG_INF))
    m = tmax if first else B.call(SC.F32Fmaxf, m_prev, tmax)
    if not first:
        f = B.call(ex2, B.call(EW.F32MulV4, minus(B, m_prev, m), L))
    ms = B.call(EW.F32MulV4, B.call(BA.GuardNegInfZero, m), L)
    p = [B.call(ex2, minus(B, B.call(EW.F32MulV4, s[c], L), ms)) for c in range(NVIS)]
    zero = None
    lanes = []
    for ln in range(4):
        cols = [c for c in range(NVIS) if _lane(c) == ln]
        if not first:
            acc = B.call(EW.F32FmaV4, l_prev[ln], f, p[cols[0]])
        elif cols:
            acc = p[cols[0]]
        else:
            zero = zero if zero is not None else word(B, 0)
            acc = zero
        for c in cols[1:]:
            acc = B.call(EW.F32AddV4, acc, p[c])
        lanes.append(acc)
    pb = [B.call(BG.F2fpBf16, x) for x in p]
    if NVIS < BN:
        pb += [word(B, 0, 16)] * (BN - NVIS)
    o = zeros32(B, D, zero) if first else B.batch(EW.F32MulV4, o_prev, f, axes=(0, None))
    for k0 in range(0, BN, 16):
        prow = Coll(A16, concat([pb[k0 + j].refs for j in range(16)]))
        o = B.batch(BG.HopperBF16WgmmaDot16, o, prow, transpose_tile(v[k0:k0 + 16], D), axes=(0, None, 0))
    return tuple_of(m, array_of(lanes), o)


FlashAttentionHeadTile = CompositeDefinition(
    "FlashAttentionHeadTile", 1, ("width", "tile", "visible", "first"), _head_tile_signature, _head_tile, doc=_head_tile.__doc__,
    refuse=_head_refuse)


def _head_end(B, D: int, st, bad_word: int):
    """A row's (or a split's) state -> (o / total, LSE); `bad_word` the LSE at a total of 0 or NaN, where the inverse is 1."""
    lg2 = _head_math()[3]
    m, l, o = st[0], st[1], st[2]
    tot = B.call(EW.F32AddV4, B.call(EW.F32AddV4, l[0], l[2]), B.call(EW.F32AddV4, l[1], l[3]))
    bad = _zero_or_nan(B, tot)
    one = word(B, ONE)
    inv = B.call(SC.SelectF32, bad, one, B.call(EW.F32DivV4, one, tot))
    lg = B.call(EW.F32MulV4, B.call(lg2, tot), word(B, LN2))
    lse = B.call(EW.F32FmaV4, m, word(B, head_scale(D)), lg)
    return B.batch(EW.F32MulV4, o, inv, axes=(0, None)), B.call(SC.SelectF32, bad, word(B, bad_word), lse)


def _head_split(B, S, q, k, v):
    """One split of one tile: its O normalized, in f32, and its LSE (-inf at a total of 0 or NaN)."""
    st = B.call(bind(FlashAttentionHeadTile, width=S.width, tile=S.tile, visible=S.visible, first=True), q, k, v)
    o, lse = _head_end(B, S.width, st, NEG_INF)
    return tuple_of(o, lse)


FlashAttentionHeadSplit = CompositeDefinition(
    "FlashAttentionHeadSplit", 1, ("width", "tile", "visible"),
    lambda S: ((("q", Array(S.width, BF16)), ("k", Array(S.tile, Array(S.width, BF16))),
                ("v", Array(S.tile, Array(S.width, BF16)))), Tuple(Array(S.width, F32), F32)),
    _head_split, doc=_head_split.__doc__, refuse=_head_refuse)


def _head_combine(B, S, o, lse):
    """The splits' O and LSE -> the row's O (bf16) and LSE: lmax the guarded max of the LSEs; e_s = expf(lse_s - lmax); the
    LSE logf((e0 + e2) + (e1 + e3)) + lmax (+inf at a sum of 0 or NaN); O the ascending fma chain of expf(lse_s - LSE) o_s."""
    _, exp, log, _ = _head_math()
    lmax = lse[0]
    for s in range(1, HEAD_SPLITS):
        lmax = B.call(SC.F32Fmaxf, lmax, lse[s])
    lmax = B.call(BA.GuardNegInfZero, lmax)
    e = [B.call(exp, minus(B, lse[s], lmax)) for s in range(HEAD_SPLITS)]
    lsum = B.call(EW.F32AddV4, B.call(EW.F32AddV4, e[0], e[2]), B.call(EW.F32AddV4, e[1], e[3]))
    logsum = B.call(SC.SelectF32, _zero_or_nan(B, lsum), word(B, POS_INF), B.call(EW.F32AddV4, B.call(log, lsum), lmax))
    acc = zeros32(B, S.width)
    for s in range(HEAD_SPLITS):
        acc = B.batch(EW.F32FmaV4, B.call(exp, minus(B, lse[s], logsum)), o[s], acc, axes=(None, 0, 0))
    return tuple_of(B.batch(BG.F2fpBf16, acc, axes=(0,)), logsum)


FlashAttentionHeadCombine = CompositeDefinition(
    "FlashAttentionHeadCombine", 1, ("width",),
    lambda S: ((("o", Array(HEAD_SPLITS, Array(S.width, F32))), ("lse", Array(HEAD_SPLITS, F32))),
               Tuple(Array(S.width, BF16), F32)),
    _head_combine, doc=_head_combine.__doc__, refuse=_head_refuse)


def _head_row(B, S, q, k, v):
    """A query row over keys 0..tiles*tile-1, ``visible`` of the last tile's keys visible. Unsplit: the last tile first, then
    tiles - 2 down to 0, then O = bf16(o / total) and the LSE (+inf at a total of 0 or NaN). Split: tile s is split s, the last
    one's keys ``visible``, the splits past ``tiles`` empty (O 0, LSE -inf), then the combine."""
    D, BN, n = S.width, S.tile, S.tiles
    if S.split:
        parts = [B.call(bind(FlashAttentionHeadSplit, width=D, tile=BN, visible=S.visible if s == n - 1 else BN),
                        q, k[s * BN:(s + 1) * BN], v[s * BN:(s + 1) * BN]) for s in range(n)]
        os, ls = [p[0].refs for p in parts], [p[1].refs for p in parts]
        if n < HEAD_SPLITS:
            os += [zeros32(B, D).refs] * (HEAD_SPLITS - n)
            ls += [word(B, NEG_INF).refs] * (HEAD_SPLITS - n)
        return B.call(bind(FlashAttentionHeadCombine, width=D), Coll(Array(HEAD_SPLITS, Array(D, F32)), concat(os)),
                      Coll(Array(HEAD_SPLITS, F32), concat(ls)))
    lo = (n - 1) * BN
    st = B.call(bind(FlashAttentionHeadTile, width=D, tile=BN, visible=S.visible, first=True), q, k[lo:lo + BN], v[lo:lo + BN])
    tile = bind(FlashAttentionHeadTile, width=D, tile=BN, visible=BN, first=False)
    for b in range(n - 2, -1, -1):
        st = B.call(tile, q, k[b * BN:(b + 1) * BN], v[b * BN:(b + 1) * BN], st[0], st[1], st[2])
    o, lse = _head_end(B, D, st, POS_INF)
    return tuple_of(B.batch(BG.F2fpBf16, o, axes=(0,)), lse)


FlashAttentionHeadRow = CompositeDefinition(
    "FlashAttentionHeadRow", 1, ("width", "tile", "tiles", "visible", "split"),
    lambda S: ((("q", Array(S.width, BF16)), ("k", Array(S.tiles * S.tile, Array(S.width, BF16))),
                ("v", Array(S.tiles * S.tile, Array(S.width, BF16)))), Tuple(Array(S.width, BF16), F32)),
    _head_row, doc=_head_row.__doc__, refuse=_head_refuse)


def _head(B, S, q, k, v):
    """Row r is `FlashAttentionHeadRow_v1{tiles = r div tile + 1, visible = r mod tile + 1}` over keys 0..tiles*tile-1."""
    outs, lses = [], []
    for r in range(S.keys):
        n = r // S.tile + 1
        y = B.call(bind(FlashAttentionHeadRow, width=S.width, tile=S.tile, tiles=n, visible=r % S.tile + 1, split=S.split),
                   q[r], k[0:n * S.tile], v[0:n * S.tile])
        outs.append(y[0])
        lses.append(y[1])
    return tuple_of(array_of(outs), array_of(lses))


def _head_signature(S):
    if r := _head_refuse({k: getattr(S, k) for k in ("keys", "width", "tile", "split")}):
        raise ValueError(f"FlashAttentionHead: {r}")
    rows = Array(S.keys, Array(S.width, BF16))
    return (("q", rows), ("k", rows), ("v", rows)), Tuple(rows, Array(S.keys, F32))


FlashAttentionHead = CompositeDefinition(
    "FlashAttentionHead", 1, ("keys", "width", "tile", "split"), _head_signature, _head,
    doc="Causal flash attention of one head's rows without flush to zero: O and each row's LSE", refuse=_head_refuse)


def head_launch(shape: tuple[int, int, int, int], dtype: str, *, causal: bool, dropout: float, scale: float | None,
                sms: int) -> dict:
    """`FlashAttentionHead_v1`'s statics for a traced ``aten._scaled_dot_product_flash_attention`` on q of ``shape`` [B, H, T, D]
    (a batch of B H heads) on a card of ``sms`` SMs: four splits of one tile of T / 4 keys where the B H T / 128 tiles fill less
    than 0.8 of the SMs, else unsplit over tiles of 128. ValueError where the kernels' choice is not known: another head width
    than 64, a non-causal call, dropout, another scale, another dtype, and a split head at T other than 1,024."""
    B, H, T, D = shape
    if dtype != "bfloat16":
        raise ValueError(f"dtype {dtype}: the kernels are bf16's")
    if D != 64:
        raise ValueError(f"head width {D}: the head-width-64 kernels'")
    if not causal or dropout:
        raise ValueError("a non-causal call or dropout")
    if scale is not None and np.float32(scale) != np.float32(D ** -0.5):
        raise ValueError(f"scale {scale}: the default, D^-0.5")
    if T % 128:
        raise ValueError(f"T = {T}: whole tiles of 128")
    if B * H * T // 128 >= 0.8 * sms:
        return {"keys": T, "width": D, "tile": 128, "split": None}
    if T != 1024:
        raise ValueError(f"T = {T}: the split head's choice is known at T = 1,024")
    return {"keys": T, "width": D, "tile": T // HEAD_SPLITS, "split": (HEAD_SPLITS, 1)}
