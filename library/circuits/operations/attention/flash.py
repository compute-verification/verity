"""Flash attention of one query token: FlashAttention-2 and -3's online softmax over key tiles, one query row per head.

    FlashAttention_v1{keys, heads, kv_heads, head_size, tile, instruction, routine, masked_from, softcap}
        softcap False: (q: heads x head_size, k, v: keys x kv_heads x head_size bf16, scale: f32) -> heads x head_size bf16
        softcap True:  (q, k, v, softcap: f32, scale: f32) -> heads x head_size bf16

Head h reads KV head h // (heads / kv_heads). A head's row is `FlashAttentionRow_v1`: the ceil(keys / tile) key tiles visited last
to first, each one `FlashAttentionTile_v1`, then ``bf16(o * inverse((l0 + l2) + (l1 + l3)))``. ``scale`` is the kernel's
``softmax_scale * log2 e`` word; with ``softcap`` the scores are ``tanh(s * softcap)`` first and ``scale`` is ``cap * log2 e``.

``instruction`` is the k16 tensor-core step (`INSTRUCTIONS`); ``routine`` the kernel (`ROUTINES`): its epilogue inverse and its
running-max guard. Tiles at or above ``masked_from`` (and a row's first) run ``Check_inf``; under fa2 an unchecked tile rescales
by the running max as it is, under fa3 it also scales the scores by it. `launch` binds the statics from a launch; the reference
is `flash_reference`."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, SpecializedDefinition, bind
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.refs import Coll, array_of, broadcast, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

__all__ = ["INSTRUCTIONS", "ROUTINES", "FlashAttention", "FlashAttentionInverse", "FlashAttentionRow", "FlashAttentionStep",
           "FlashAttentionStepShared", "FlashAttentionTile", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
A16 = Array(16, BF16)

FlashAttentionInverse = definition("FlashAttentionInverse", 1, BA.fa3_inv_sum, (("sum", F32),), F32,
                                   doc="FA3's Softmax::finalize: (sum == 0 || sum != sum) ? 0 : MUFU.RCP(sum)")

#: the k16 tensor-core step of each instruction
INSTRUCTIONS = {"ampere_mma": BG.AmpereBF16TcDot16, "hopper_wgmma": BG.HopperBF16WgmmaDot16}
#: each kernel's epilogue inverse of the row sum
ROUTINES = {"fa2": BA.Fa2InvSum, "fa3": FlashAttentionInverse}


def _bits(B):
    """The zero bit, called once per body, and zeros of any type over it."""
    zero = B.call(BL.constant(0)).refs[0]
    return lambda t: Coll(t, broadcast(*zero, t.leaves))


def _transpose(vblk: Coll, D: int) -> Coll:
    """``vblk`` (16 keys x D bf16) as D columns of 16 keys."""
    return Coll(Array(D, A16), concat([strided_view(vblk, 16 * d, 16, 16 * D, 1, 256) for d in range(D)]))


# --- one k16 step, cut at the operand a row of steps shares ------------------------------------------------------------------

def _step_signature(S):
    return (((("a", Array(S.width, BF16)), ("b", A16)) + ((("acc", F32),) if S.accumulate else ())), F32)


def _step(S):
    if not 1 <= S.width <= 16 or S.instruction not in INSTRUCTIONS:
        raise ValueError(f"FlashAttentionStep: width {S.width} outside 1..16 or no instruction {S.instruction!r} ({sorted(INSTRUCTIONS)})")
    pad, zero = [const_bits(0, 16)] * (16 - S.width), const_bits(0, 32)
    dot = INSTRUCTIONS[S.instruction]
    dot = dot.defn.build if isinstance(dot, SpecializedDefinition) else dot.build

    def build(C, *els):
        a, b = els[:S.width], els[S.width:S.width + 16]
        return dot(C, els[S.width + 16] if S.accumulate else zero, *a, *pad, *b)
    return build


FlashAttentionStepShared, FlashAttentionStep = EW.shared_specialized(
    ("FlashAttentionStepShared", "FlashAttentionStep"), 1, ("instruction", "width", "accumulate"), _step, _step_signature, 0,
    ("the gates of the k16 step DOT(acc, a ++ 0^(16 - width), b) that read only a, once per row of steps sharing a",
     "the k16 step DOT(acc, a ++ 0^(16 - width), b) from a's own gates (acc = +0 unless accumulate)"))


def _step_row(B, instruction: str, a: Coll, bs: Coll, acc: Coll | None, axis: int = 0) -> Coll:
    S = {"instruction": instruction, "width": a.type.n, "accumulate": acc is not None}
    own = B.call(bind(FlashAttentionStepShared, **S), a)
    if acc is None:
        return B.batch(bind(FlashAttentionStep, **S), a, bs, own, axes=(None, axis, None))
    return B.batch(bind(FlashAttentionStep, **S), a, bs, acc, own, axes=(None, axis, 0, None))


def _shared():
    """The pointwise rows a tile shares an operand across, the pointwise operation's Definitions."""
    from op_circuits.registry import boolean_attention as P

    return P


def _scale_row(B, xs: Coll, s: Coll, bf16: bool = False) -> Coll:
    P = _shared()
    scalar, element = (P.ScaleRowF32FtzBf16Scalar, P.ScaleRowF32FtzBf16Element) if bf16 else (P.ScaleRowF32FtzScalar,
                                                                                              P.ScaleRowF32FtzElement)
    return B.batch(element, xs, s, B.call(scalar, s), axes=(0, None, None))


# --- one key tile ----------------------------------------------------------------------------------------------------------------

def _lane(c: int) -> int:
    """The accumulator lane of score column c: thread (c % 8) / 2's of the quad."""
    return (c % 8) // 2


def _tile_signature(S):
    if S.tile % 16 or S.head_size % 16 or not 1 <= S.visible <= S.tile:
        raise ValueError(f"FlashAttentionTile: tile {S.tile} and head_size {S.head_size} are multiples of 16, 1 <= visible "
                         f"{S.visible} <= tile")
    if S.first and not S.checked:
        raise ValueError("FlashAttentionTile: a row's first tile runs Check_inf")
    if S.routine not in ROUTINES or (S.softcap and S.routine != "fa2"):
        raise ValueError(f"FlashAttentionTile: no routine {S.routine!r}{' with softcap' if S.softcap else ''}")
    D, BN = S.head_size, S.tile
    words = (("softcap", F32), ("scale", F32)) if S.softcap else (("scale", F32),)
    return ((("q", Array(D, BF16)), ("k", Array(BN, Array(D, BF16))), ("v", Array(BN, Array(D, BF16))), ("m_prev", F32),
             ("l_prev", Array(4, F32)), ("o_prev", Array(D, F32))) + words, Tuple(F32, Array(4, F32), Array(D, F32)))


def _tile(B, S, q, k, v, m_prev, l_prev, o_prev, *words):
    """One tile's scores, running max, rescale, P = ex2(s * scale - max * scale), lane sums and o = o * rescale + P V."""
    if S.softcap:
        return _softcap_tile(B, S, q, k, v, m_prev, l_prev, o_prev, *words)
    D, NVIS, FIRST, check = S.head_size, S.visible, S.first, S.checked
    guard_max = check or S.routine == "fa2"
    (scale,) = words
    zeros = _bits(B)
    kq = k[0:NVIS].reshape(Array(NVIS, Array(D // 16, A16)))
    acc = None
    for t in range(D // 16):
        acc = _step_row(B, S.instruction, q[16 * t:16 * t + 16], kq.take(1, t), acc)
    s = list(acc)
    bmax = s[0]
    for j in range(1, NVIS):
        bmax = B.call(BA.F32Max, bmax, s[j])
    m_new = bmax if FIRST else B.call(BA.F32Max, m_prev, bmax)
    m_use = B.call(BA.GuardNegInfZero, m_new) if check or guard_max else m_new
    rescale = None
    if not FIRST:
        rescale = B.call(BM.MufuEx2Ftz, B.call(BA.F32MulFtz, B.call(BA.F32SubFtz, m_prev, m_use if check else m_new), scale))
    max_scaled = B.call(BA.F32MulFtz, m_use if guard_max else m_new, scale)
    P = _shared()
    bc = Coll(Array(2, F32), concat([scale.refs, max_scaled.refs]))
    args = B.batch(P.FmaSubRowF32FtzElement, acc, bc, B.call(P.FmaSubRowF32FtzScalar, bc), axes=(0, None, None))
    p = list(B.batch(BM.MufuEx2Ftz, args, axes=(0,)))
    cols = [[j for j in range(NVIS) if _lane(j) == ln] for ln in range(4)]
    lanes = [p[cs[0]] if cs else zeros(F32) for cs in cols]
    if not FIRST:
        lanes = list(B.batch(P.FmaRowF32FtzElement, rescale, l_prev, array_of(lanes), B.call(P.FmaRowF32FtzScalar, rescale),
                             axes=(None, 0, 0, None)))
    for ln, cs in enumerate(cols):
        for j in cs[1:]:
            lanes[ln] = B.call(BA.F32AddFtz, lanes[ln], p[j])
    pb = [B.call(BG.F2fpBf16, x) for x in p]
    o = None if FIRST else _scale_row(B, o_prev, rescale)
    for k0 in range(0, min(S.tile, NVIS), 16):
        nv = min(16, NVIS - k0)
        prow = Coll(Array(nv, BF16), concat([pb[k0 + j].refs for j in range(nv)]))
        o = _step_row(B, S.instruction, prow, _transpose(v[k0:k0 + 16], D), o)
    return tuple_of(m_new, array_of(lanes), o)


def _softcap_tile(B, S, q, k, v, m_prev, l_prev, o_prev, softcap, scale):
    """The tile with the scores capped, ``tanh(dot(q, k) * softcap)`` (MUFU.TANH), each score its own whole dot."""
    D, NVIS, FIRST, check = S.head_size, S.visible, S.first, S.checked
    DOT = INSTRUCTIONS[S.instruction]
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
        o = list(B.batch(DOT, array_of(o), prow, _transpose(v[k0:k0 + 16], D), axes=(0, None, 0)))
    return tuple_of(m_new, array_of(lanes), array_of(o))


FlashAttentionTile = CompositeDefinition(
    "FlashAttentionTile", 1, ("head_size", "visible", "first", "tile", "instruction", "routine", "checked", "softcap"),
    _tile_signature, _tile, doc=_tile.__doc__, conformance="exact-model-tested")


# --- one query row of one head ---------------------------------------------------------------------------------------------

def _words(S) -> tuple:
    return (("softcap", F32), ("scale", F32)) if S.softcap else (("scale", F32),)


def _row_signature(S):
    nb = -(-S.keys // S.tile)
    if not 0 <= S.masked_from <= nb - 1:
        raise ValueError(f"FlashAttentionRow: masked_from {S.masked_from} outside tiles 0..{nb - 1}")
    D = S.head_size
    return ((("q", Array(D, BF16)), ("k", Array(S.keys, Array(D, BF16))), ("v", Array(S.keys, Array(D, BF16)))) + _words(S),
            Array(D, BF16))


def _row(B, S, q, k, v, *words):
    """Tiles last to first, tile b checked from ``masked_from``, then bf16(o * inverse((l0 + l2) + (l1 + l3)))."""
    T, D, BN = S.keys, S.head_size, S.tile
    zeros = _bits(B)
    nb = -(-T // BN)
    m = l = o = None
    for b in range(nb - 1, -1, -1):
        lo, hi = b * BN, min(T, (b + 1) * BN)
        kb, vb = k[lo:hi], v[lo:hi]
        if hi - lo < BN:
            pad = zeros(Array(BN - hi + lo, Array(D, BF16))).refs
            kb = Coll(Array(BN, Array(D, BF16)), concat([kb.refs, pad]))
            vb = Coll(Array(BN, Array(D, BF16)), concat([vb.refs, pad]))
        first = b == nb - 1
        tile = bind(FlashAttentionTile, head_size=D, visible=hi - lo, first=first, tile=BN, instruction=S.instruction,
                    routine=S.routine, checked=first or b >= S.masked_from, softcap=S.softcap)
        if first:
            m, l, o = zeros(F32), zeros(Array(4, F32)), zeros(Array(D, F32))
        st = B.call(tile, q, kb, vb, m, l, o, *words)
        m, l, o = st[0], st[1], st[2]
    total = B.call(BA.F32AddFtz, B.call(BA.F32AddFtz, l[0], l[2]), B.call(BA.F32AddFtz, l[1], l[3]))
    inverse = B.call(ROUTINES[S.routine], total)
    if S.softcap:
        return B.batch(BG.F2fpBf16, B.batch(BA.F32MulFtz, o, inverse, axes=(0, None)), axes=(0,))
    return _scale_row(B, o, inverse, bf16=True)


_ROW = ("keys", "head_size", "tile", "instruction", "routine", "masked_from", "softcap")
FlashAttentionRow = CompositeDefinition("FlashAttentionRow", 1, _ROW, _row_signature, _row, doc=_row.__doc__,
                                        conformance="exact-model-tested")


# --- the operation ---------------------------------------------------------------------------------------------------------

def _signature(S):
    if S.heads % S.kv_heads:
        raise ValueError(f"FlashAttention: kv_heads {S.kv_heads} does not divide heads {S.heads}")
    D = S.head_size
    return ((("q", Array(S.heads, Array(D, BF16))), ("k", Array(S.keys, Array(S.kv_heads, Array(D, BF16)))),
             ("v", Array(S.keys, Array(S.kv_heads, Array(D, BF16))))) + _words(S), Array(S.heads, Array(D, BF16)))


def _body(B, S, q, k, v, *words):
    """Head h is `FlashAttentionRow_v1` over KV head h // (heads / kv_heads); every row reads the same words."""
    T, KVH, D = S.keys, S.kv_heads, S.head_size
    G, W = S.heads // KVH, 16 * D
    row = bind(FlashAttentionRow, **{n: getattr(S, n) for n in _ROW})
    outs = []
    for g in range(KVH):
        kg = Coll(Array(T, Array(D, BF16)), strided_view(k, g * W, W, KVH * W, 1, T * W))
        vg = Coll(Array(T, Array(D, BF16)), strided_view(v, g * W, W, KVH * W, 1, T * W))
        outs.append(B.batch(row, q[g * G:(g + 1) * G], kg, vg, *words, axes=(0, None, None) + (None,) * len(words)))
    return Coll(Array(S.heads, Array(D, BF16)), concat([o.refs for o in outs]))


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


def launch(architecture: str, keys: int, heads: int, kv_heads: int, head_size: int, row: int = 0, queries: int = 1,
           causal: bool = True, softcap: bool = False) -> dict:
    """The statics of query row ``row`` of a sequence of ``queries`` query rows over ``keys`` keys: FA3 on sm90, FA2 on the
    mma.sync of sm80 or, on sm120, its Hopper BF16 pipeline (FA2's one-split align kernel, tile 128 at head size <= 64 else 64)."""
    if not 0 <= row < queries <= keys:
        raise ValueError(f"row {row} of {queries} query rows over {keys} keys")
    statics = dict(keys=keys - queries + row + 1, heads=heads, kv_heads=kv_heads, head_size=head_size, softcap=softcap)
    if architecture == "sm90":
        group = heads // kv_heads
        tile_rows, tile = _fa3_tile(head_size, queries, group)
        if tile_rows % group:
            raise ValueError(f"FA3: {group} query heads per KV head do not divide the tile's {tile_rows} rows")
        T = statics["keys"]
        first_row = (row * group // tile_rows) * tile_rows // group
        return dict(statics, tile=tile, instruction="hopper_wgmma", routine="fa3", masked_from=(first_row + T - 1 - row) // tile)
    if architecture not in ("sm80", "sm120"):
        raise ValueError(f"no flash attention rule on {architecture!r}")
    tile = 128 if head_size <= 64 else 64
    nb = -(-keys // tile)
    if causal:
        top = min(nb, -(-((row // FA2_TILE_ROWS + 1) * FA2_TILE_ROWS + keys - queries) // tile))
        masked_from = max(0, top - (-(-FA2_TILE_ROWS // tile) + 1))
    elif queries == 1:
        masked_from = nb - 1
    else:
        raise ValueError(f"FA2: a non-causal launch has one query row, not {queries}")
    return dict(statics, tile=tile, instruction="ampere_mma" if architecture == "sm80" else "hopper_wgmma", routine="fa2",
                masked_from=masked_from)
