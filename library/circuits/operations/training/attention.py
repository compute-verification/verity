"""Causal self-attention of a training step, forward and backward, as torch on CUDA computes it with bf16 values at the default
scale D^-0.5.

    CausalAttention_v1{routine, keys, heads, kv_heads, width, tile, split}
        flash_attention_2: (q, k, v: keys x width bf16) -> (o: keys x width bf16, lse: keys f32)
        eager:             (q: keys x heads*width bf16, k, v: keys x kv_heads*width, n: keys u16 position)
                           -> (o: keys x heads*width bf16, y: keys x heads x keys f32, p: keys x heads x keys bf16)
    CausalAttentionBackward_v1{routine, keys, heads, kv_heads, width, query_tile, tile, buffers}
        flash_attention_2: (do, q, k, v, o: keys x width bf16, lse: keys f32) -> (dq, dk, dv: keys x width bf16)
        eager:             (do, q, k, v, y, p as the forward's) -> (dq: keys x heads*width, dk, dv: keys x kv_heads*width)

q and k arrive with the rotary embedding applied; the step applies it, and its backward, outside. The forward returns what its
backward reads besides q, k and v: the LSE (flash) or the softmax rows y and their bf16 copy p (eager).

``routine`` "flash_attention_2" is torch's FlashAttention-2 (`aten._scaled_dot_product_flash_attention` and its backward), built
without fast math: every f32 operation is the GPU's without flush to zero, ``ex2.approx.f32`` (`Exp2F32_v1{ex2_approx}`), the
combine's ``expf`` and ``logf`` (`ExpF32_v1{cuda_expf}`, `LogF32_v1{cuda_logf}`) and MUFU.LG2 (`Log2F32_v1{special_function}`),
one head (heads = kv_heads = 1). The forward visits a row's key tiles from its diagonal one down (`CausalAttentionTile_v1`,
`CausalAttentionRow_v1`); with ``split`` (4, 1) four splits of one tile each run to `CausalAttentionSplit_v1` and merge in
`CausalAttentionCombine_v1`. The backward recomputes P from the LSE: per key tile of ``tile`` keys, the query tiles of
``query_tile`` rows from the last down to the key tile's first (`CausalAttentionBackwardRowSum_v1`,
`CausalAttentionBackwardRow_v1`, `CausalAttentionBackwardKey_v1`, `CausalAttentionBackwardKeyEnd_v1`); a row's dQ parts are
added into ``buffers`` buffers by flushing atomics and then in turn (`CausalAttentionBackwardQueryEnd_v1`), torch's
deterministic algorithms.

``routine`` "eager" is transformers' eager attention: per query row the scores' bmm over the heads (`BatchedGemm_v2`), the
scaled, masked softmax row (`CausalAttentionSoftmaxRow_v1`; row i sees n[i] keys), and P's row against Vᵀ; query head h reads
KV head h // (heads / kv_heads). Its backward is dP, `CausalAttentionBackwardSoftmaxRow_v1`, the dV, dQ and dK bmm's and the
sum of each KV head's query heads (`CausalAttentionBackwardHeadSum_v1`). `SoftmaxWarp_v1` and `SoftmaxWarpBackward_v1` are
torch's f32 warp softmax kernels the rows run (the block kernel is `Softmax_v1`). `launch` binds the statics from a traced
operation; the reference is `attention_reference`.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, const_bits, mux, or_reduce
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import attention as AT
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as GM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.boolean.mufu import mufu_ex2
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.ports import In, Ports
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import cublas_bf16 as CB
from op_circuits.registry.boolean_moe import nv_expf_in, nv_expf_out
from op_circuits.registry.torch_train import Transpose
from operations.attention.sparse_mla import f32_bits, scale_log2_bits
from operations.math import libdevice as LD

__all__ = ["ROUTINES", "SPLITS", "CausalAttention", "CausalAttentionBackward", "CausalAttentionBackwardHeadSum",
           "CausalAttentionBackwardKey", "CausalAttentionBackwardKeyEnd", "CausalAttentionBackwardQueryEnd",
           "CausalAttentionBackwardRow", "CausalAttentionBackwardRowSum", "CausalAttentionBackwardSoftmaxRow",
           "CausalAttentionCombine", "CausalAttentionRow", "CausalAttentionSoftmaxRow", "CausalAttentionSplit",
           "CausalAttentionTile", "OPERATIONS", "SoftmaxWarp", "SoftmaxWarpBackward", "launch"]

BIT = BL.BIT
BF16 = Array(16, BIT)
F32 = Array(32, BIT)
U16 = Array(16, BIT)
A16 = Array(16, BF16)

ROUTINES = ("flash_attention_2", "eager")
#: the split-KV forward's splits, one key tile each
SPLITS = 4
POS_INF, NEG_INF, ONE, LN2, LOG2E = 0x7F800000, 0xFF800000, 0x3F800000, 0x3F317218, 0x3FB8AA3B
#: the eager softmax kernels' row limits, and repeat_kv's most query heads a KV head
MAX_FORWARD, MAX_BACKWARD, MAX_REPEATS = 2048, 1024, 16
#: ``torch.finfo(torch.bfloat16).min``, the eager mask's word for a key the query does not see
BF16_MIN = 0xFF7F
#: ``quiet_NaN()``, the softmax's output on a zero sum
QNAN = 0x7FC00000
#: a `Transpose_v1` tile's most rows and columns
TRANSPOSE_TILE = 128

_EX2 = bind(LD.Exp2F32, routine="ex2_approx")
_EXP = bind(LD.ExpF32, routine="cuda_expf")
_LOG = bind(LD.LogF32, routine="cuda_logf")
_LG2 = bind(LD.Log2F32, routine="special_function")


def _scale(D: int) -> int:
    """float(D^-0.5), the softmax scale's f32 word."""
    return f32_bits(float(np.float32(D ** -0.5)))


def _c(B, bits: int, width: int = 32):
    return B.call(boolean_version(const(width, bits)))


def _sub(B, a, b):
    """a - b: FADD of a and b negated."""
    return B.call(EW.F32AddV4, a, B.call(SC.F32Neg, b))


def _bad(B, x):
    """x is 0 or NaN."""
    return B.call(SC.BitOr, B.call(SC.F32Eq, x, _c(B, 0)), B.call(SC.BitNot, B.call(SC.F32Eq, x, x)))


def _zeros(B, n: int, zero=None) -> Coll:
    z = zero if zero is not None else _c(B, 0)
    return Coll(Array(n, F32), concat([z.refs] * n))


def _columns(rows: Coll, D: int) -> Coll:
    """16 rows of D bf16 words as D columns of 16."""
    return Coll(Array(D, A16), concat([strided_view(rows, 16 * d, 16, 16 * D, 1, 256) for d in range(D)]))


def _steps(B, acc: Coll, a: Coll, b: Coll, D: int) -> Coll:
    """acc[d] += sum_i a[i] b[i][d] by k16 steps over i in turn: a is n bf16 words, b n rows of D."""
    for s in range(a.type.n // 16):
        acc = B.batch(GM.HopperBF16WgmmaDot16, acc, Coll(A16, a[16 * s:16 * s + 16].refs), _columns(b[16 * s:16 * s + 16], D),
                      axes=(0, None, 0))
    return acc


def _lane(c: int) -> int:
    """The accumulator lane of score column c: thread (c % 8) / 2's of the quad."""
    return (c % 8) // 2


def _whole(name: str, n, multiple: int, least: int = None) -> str | None:
    least = multiple if least is None else least
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < least or n % multiple):
        return f"{name} = {n!r}: a positive multiple of {multiple}"
    return None


# --- flash_attention_2: the forward ----------------------------------------------------------------------------------------

def _flash_refuse(b: dict) -> str | None:
    tile, visible, tiles, split = b.get("tile"), b.get("visible"), b.get("tiles"), b.get("split")
    for r in (_whole("width", b.get("width"), 16), _whole("tile", tile, 16)):
        if r:
            return r
    if visible is not None and tile is not None and not 1 <= visible <= tile:
        return f"visible = {visible}: a row's diagonal tile shows 1 to tile = {tile} keys"
    if split not in (None, (SPLITS, 1)):
        return f"split = {split!r}: None or ({SPLITS}, 1), four splits of one tile"
    if tiles is not None and not (1 <= tiles <= (SPLITS if split else tiles)):
        return f"tiles = {tiles}: a row visits 1 to {SPLITS if split else 'any'} tiles"
    return None


def _tile_signature(S):
    kv = Array(S.tile, Array(S.width, BF16))
    params = (("q", Array(S.width, BF16)), ("k", kv), ("v", kv))
    if not S.first:
        params += (("m_prev", F32), ("l_prev", Array(4, F32)), ("o_prev", Array(S.width, F32)))
    return params, Tuple(F32, Array(4, F32), Array(S.width, F32))


def _tile(B, S, q, k, v, m_prev=None, l_prev=None, o_prev=None):
    """A key tile of a query row: keys 0..visible-1 visible, the rest masked (-inf, and once in the max); P = ex2(s L - guard(m)
    L), L = D^-0.5 log2 e; lane j of four sums the probabilities of columns c with (c mod 8) div 2 = j in ascending c, past the
    first tile from fma(l, rescale, p); o += bf16(P) V over the tile's every key."""
    D, BN, NVIS, first = S.width, S.tile, S.visible, S.first
    L = _c(B, scale_log2_bits(D ** -0.5))
    dot = bind(GM.DotBf16, K=D, DOT=GM.HopperBF16WgmmaDot16)
    s = [B.call(dot, q, k[c]) for c in range(NVIS)]
    tmax = s[0]
    for c in range(1, NVIS):
        tmax = B.call(SC.F32Fmaxf, tmax, s[c])
    if NVIS < BN:
        tmax = B.call(SC.F32Fmaxf, tmax, _c(B, NEG_INF))
    m = tmax if first else B.call(SC.F32Fmaxf, m_prev, tmax)
    if not first:
        f = B.call(_EX2, B.call(EW.F32MulV4, _sub(B, m_prev, m), L))
    ms = B.call(EW.F32MulV4, B.call(AT.GuardNegInfZero, m), L)
    p = [B.call(_EX2, _sub(B, B.call(EW.F32MulV4, s[c], L), ms)) for c in range(NVIS)]
    zero = None
    lanes = []
    for ln in range(4):
        cols = [c for c in range(NVIS) if _lane(c) == ln]
        if not first:
            acc = B.call(EW.F32FmaV4, l_prev[ln], f, p[cols[0]])
        elif cols:
            acc = p[cols[0]]
        else:
            zero = zero if zero is not None else _c(B, 0)
            acc = zero
        for c in cols[1:]:
            acc = B.call(EW.F32AddV4, acc, p[c])
        lanes.append(acc)
    pb = [B.call(GM.F2fpBf16, x) for x in p]
    if NVIS < BN:
        pb += [_c(B, 0, 16)] * (BN - NVIS)
    o = _zeros(B, D, zero) if first else B.batch(EW.F32MulV4, o_prev, f, axes=(0, None))
    for k0 in range(0, BN, 16):
        prow = Coll(A16, concat([pb[k0 + j].refs for j in range(16)]))
        o = B.batch(GM.HopperBF16WgmmaDot16, o, prow, _columns(v[k0:k0 + 16], D), axes=(0, None, 0))
    return tuple_of(m, array_of(lanes), o)


CausalAttentionTile = CompositeDefinition(
    "CausalAttentionTile", 1, ("width", "tile", "visible", "first"), _tile_signature, _tile, doc=_tile.__doc__,
    refuse=_flash_refuse)


def _end(B, D: int, st, bad_word: int):
    """A row's (or a split's) state -> (o / total, LSE); `bad_word` the LSE at a total of 0 or NaN, where the inverse is 1."""
    m, l, o = st[0], st[1], st[2]
    tot = B.call(EW.F32AddV4, B.call(EW.F32AddV4, l[0], l[2]), B.call(EW.F32AddV4, l[1], l[3]))
    bad = _bad(B, tot)
    one = _c(B, ONE)
    inv = B.call(SC.SelectF32, bad, one, B.call(EW.F32DivV4, one, tot))
    lg = B.call(EW.F32MulV4, B.call(_LG2, tot), _c(B, LN2))
    lse = B.call(EW.F32FmaV4, m, _c(B, _scale(D)), lg)
    return B.batch(EW.F32MulV4, o, inv, axes=(0, None)), B.call(SC.SelectF32, bad, _c(B, bad_word), lse)


def _split_signature(S):
    kv = Array(S.tile, Array(S.width, BF16))
    return (("q", Array(S.width, BF16)), ("k", kv), ("v", kv)), Tuple(Array(S.width, F32), F32)


def _split(B, S, q, k, v):
    """One split of one tile: its O normalized, in f32, and its LSE (-inf at a total of 0 or NaN)."""
    st = B.call(bind(CausalAttentionTile, width=S.width, tile=S.tile, visible=S.visible, first=True), q, k, v)
    o, lse = _end(B, S.width, st, NEG_INF)
    return tuple_of(o, lse)


CausalAttentionSplit = CompositeDefinition(
    "CausalAttentionSplit", 1, ("width", "tile", "visible"), _split_signature, _split, doc=_split.__doc__, refuse=_flash_refuse)


def _combine_signature(S):
    return (("o", Array(SPLITS, Array(S.width, F32))), ("lse", Array(SPLITS, F32))), Tuple(Array(S.width, BF16), F32)


def _combine(B, S, o, lse):
    """The splits' O and LSE -> the row's O (bf16) and LSE: lmax the guarded max of the LSEs; e_s = expf(lse_s - lmax); the
    LSE logf((e0 + e2) + (e1 + e3)) + lmax (+inf at a sum of 0 or NaN); O the ascending fma chain of expf(lse_s - LSE) o_s."""
    lmax = lse[0]
    for s in range(1, SPLITS):
        lmax = B.call(SC.F32Fmaxf, lmax, lse[s])
    lmax = B.call(AT.GuardNegInfZero, lmax)
    e = [B.call(_EXP, _sub(B, lse[s], lmax)) for s in range(SPLITS)]
    lsum = B.call(EW.F32AddV4, B.call(EW.F32AddV4, e[0], e[2]), B.call(EW.F32AddV4, e[1], e[3]))
    logsum = B.call(SC.SelectF32, _bad(B, lsum), _c(B, POS_INF), B.call(EW.F32AddV4, B.call(_LOG, lsum), lmax))
    acc = _zeros(B, S.width)
    for s in range(SPLITS):
        acc = B.batch(EW.F32FmaV4, B.call(_EXP, _sub(B, lse[s], logsum)), o[s], acc, axes=(None, 0, 0))
    return tuple_of(B.batch(GM.F2fpBf16, acc, axes=(0,)), logsum)


CausalAttentionCombine = CompositeDefinition(
    "CausalAttentionCombine", 1, ("width",), _combine_signature, _combine, doc=_combine.__doc__, refuse=_flash_refuse)


def _row_signature(S):
    kv = Array(S.tiles * S.tile, Array(S.width, BF16))
    return (("q", Array(S.width, BF16)), ("k", kv), ("v", kv)), Tuple(Array(S.width, BF16), F32)


def _row(B, S, q, k, v):
    """A query row over keys 0..tiles*tile-1, ``visible`` of the last tile's keys visible. Unsplit: the last tile first, then
    tiles - 2 down to 0, then O = bf16(o / total) and the LSE (+inf at a total of 0 or NaN). Split: tile s is split s, the last
    one's keys ``visible``, the splits past ``tiles`` empty (O 0, LSE -inf), then the combine."""
    D, BN, n = S.width, S.tile, S.tiles
    if S.split:
        parts = [B.call(bind(CausalAttentionSplit, width=D, tile=BN, visible=S.visible if s == n - 1 else BN),
                        q, k[s * BN:(s + 1) * BN], v[s * BN:(s + 1) * BN]) for s in range(n)]
        os, ls = [p[0].refs for p in parts], [p[1].refs for p in parts]
        if n < SPLITS:
            os += [_zeros(B, D).refs] * (SPLITS - n)
            ls += [_c(B, NEG_INF).refs] * (SPLITS - n)
        return B.call(bind(CausalAttentionCombine, width=D), Coll(Array(SPLITS, Array(D, F32)), concat(os)),
                      Coll(Array(SPLITS, F32), concat(ls)))
    lo = (n - 1) * BN
    st = B.call(bind(CausalAttentionTile, width=D, tile=BN, visible=S.visible, first=True), q, k[lo:lo + BN], v[lo:lo + BN])
    tile = bind(CausalAttentionTile, width=D, tile=BN, visible=BN, first=False)
    for b in range(n - 2, -1, -1):
        st = B.call(tile, q, k[b * BN:(b + 1) * BN], v[b * BN:(b + 1) * BN], st[0], st[1], st[2])
    o, lse = _end(B, D, st, POS_INF)
    return tuple_of(B.batch(GM.F2fpBf16, o, axes=(0,)), lse)


CausalAttentionRow = CompositeDefinition(
    "CausalAttentionRow", 1, ("width", "tile", "tiles", "visible", "split"), _row_signature, _row, doc=_row.__doc__,
    refuse=_flash_refuse)


def _flash(B, S, q, k, v):
    outs, lses = [], []
    for r in range(S.keys):
        n = r // S.tile + 1
        y = B.call(bind(CausalAttentionRow, width=S.width, tile=S.tile, tiles=n, visible=r % S.tile + 1, split=S.split),
                   q[r], k[0:n * S.tile], v[0:n * S.tile])
        outs.append(y[0])
        lses.append(y[1])
    return tuple_of(array_of(outs), array_of(lses))


# --- flash_attention_2: the backward ---------------------------------------------------------------------------------------

def _bwd_refuse(b: dict) -> str | None:
    D, BM, BN, visible = b.get("width"), b.get("query_tile"), b.get("tile"), b.get("visible")
    for r in (_whole("width", D, 32), _whole("query_tile", BM, 16), _whole("tile", BN, 16)):
        if r:
            return r
    if BM is not None and BN is not None and BN % BM:
        return f"tile = {BN}: a key tile starts at a query tile (a multiple of query_tile = {BM})"
    if visible is not None and BN is not None and not 1 <= visible <= BN:
        return f"visible = {visible}: a row of a visited tile sees 1 to tile = {BN} of its keys"
    for name in ("parts", "buffers"):
        n = b.get(name)
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            return f"{name} = {n!r}: a row has at least one part, in at least one buffer"
    return None


def _vec(S):
    return Array(S.width, BF16)


def _rows(S, n: int, t=BF16):
    return Array(n, Array(S.width, t))


def _row_sum(B, S, do, o, lse):
    """A query row's dP sum and scaled LSE: dPsum = dO . O, each of the row's W / 8 threads (W = 64 at a width that is a multiple
    of 64, else 32) taking its 8 head dims of each page, the second by FMUL, then the first and the rest in turn by FFMA, and the
    threads adding by a butterfly; ms = guard(lse) log2 e."""
    D = S.width
    Wd = 64 if D % 64 == 0 else 32
    x = []
    for t in range(Wd // 8):
        acc = None
        dims = [page * Wd + 8 * t + e for page in range(D // Wd) for e in range(8)]
        for d in (dims[1], dims[0], *dims[2:]):
            a, b = B.call(SC.Bf16ToF32, do[d]), B.call(SC.Bf16ToF32, o[d])
            acc = B.call(EW.F32MulV4, a, b) if acc is None else B.call(EW.F32FmaV4, a, b, acc)
        x.append(acc)
    while len(x) > 1:
        half = len(x) // 2
        x = [B.call(EW.F32AddV4, x[t], x[t + half]) for t in range(half)]
    return tuple_of(x[0], B.call(EW.F32MulV4, B.call(AT.GuardNegInfZero, lse), _c(B, LOG2E)))


CausalAttentionBackwardRowSum = CompositeDefinition(
    "CausalAttentionBackwardRowSum", 1, ("width",),
    lambda S: ((("do", _vec(S)), ("o", _vec(S)), ("lse", F32)), Tuple(F32, F32)), _row_sum, doc=_row_sum.__doc__,
    refuse=_bwd_refuse)


def _bwd_row(B, S, q, k, v, do, dpsum, ms):
    """A query row against a key tile whose keys 0..visible-1 it sees: P = ex2(s L - ms) and dS = P (dP - dPsum) of the tile's
    keys in bf16 (a masked key's P from -inf, its dP computed too), and the row's dQ part, tile / 16 k16 steps of dS and the keys
    from +0."""
    D, BN, NVIS = S.width, S.tile, S.visible
    L = _c(B, scale_log2_bits(D ** -0.5))
    dot = bind(GM.DotBf16, K=D, DOT=GM.HopperBF16WgmmaDot16)
    minus_ms, minus_dpsum = B.call(SC.F32Neg, ms), B.call(SC.F32Neg, dpsum)
    if NVIS < BN:
        masked = B.call(_EX2, B.call(EW.F32AddV4, _c(B, NEG_INF), minus_ms))
        masked16 = B.call(GM.F2fpBf16, masked)
    pb, dsb = [], []
    for c in range(BN):
        if c < NVIS:
            p = B.call(_EX2, B.call(EW.F32AddV4, B.call(EW.F32MulV4, B.call(dot, q, k[c]), L), minus_ms))
        pb.append(B.call(GM.F2fpBf16, p) if c < NVIS else masked16)
        dp = B.call(EW.F32AddV4, B.call(dot, do, v[c]), minus_dpsum)
        dsb.append(B.call(GM.F2fpBf16, B.call(EW.F32MulV4, p if c < NVIS else masked, dp)))
    ds = array_of(dsb)
    return tuple_of(array_of(pb), ds, _steps(B, _zeros(B, D), ds, k, D))


CausalAttentionBackwardRow = CompositeDefinition(
    "CausalAttentionBackwardRow", 1, ("width", "tile", "visible"),
    lambda S: ((("q", _vec(S)), ("k", _rows(S, S.tile)), ("v", _rows(S, S.tile)), ("do", _vec(S)), ("dpsum", F32),
                ("ms", F32)), Tuple(Array(S.tile, BF16), Array(S.tile, BF16), Array(S.width, F32))),
    _bwd_row, doc=_bwd_row.__doc__, refuse=_bwd_refuse)


def _key_signature(S):
    col, acc = Array(S.query_tile, BF16), Tuple(Array(S.width, F32), Array(S.width, F32))
    params = (("p", col), ("ds", col), ("do", _rows(S, S.query_tile)), ("q", _rows(S, S.query_tile)))
    return (params if S.first else params + (("acc", acc),)), acc


def _key(B, S, p, ds, do, q, acc=None):
    """A key through a query tile, its column p of P and ds of dS: (dV, dK) += (sum_i p_i dO_i, sum_i ds_i q_i), query_tile / 16
    k16 steps each over the tile's rows in turn, from +0 in its thread block's first query tile."""
    if S.first:
        zeros = _zeros(B, S.width)
        return tuple_of(_steps(B, zeros, p, do, S.width), _steps(B, zeros, ds, q, S.width))
    return tuple_of(_steps(B, acc[0], p, do, S.width), _steps(B, acc[1], ds, q, S.width))


CausalAttentionBackwardKey = CompositeDefinition(
    "CausalAttentionBackwardKey", 1, ("width", "query_tile", "first"), _key_signature, _key, doc=_key.__doc__,
    refuse=_bwd_refuse)


def _key_end(B, S, acc):
    """A key's (dV, dK) accumulators after its last query tile -> (dK, dV): dK = bf16(dK D^-0.5), dV = bf16(dV)."""
    scaled = B.batch(EW.F32MulV4, acc[1], _c(B, _scale(S.width)), axes=(0, None))
    return tuple_of(B.batch(GM.F2fpBf16, scaled, axes=(0,)), B.batch(GM.F2fpBf16, acc[0], axes=(0,)))


CausalAttentionBackwardKeyEnd = CompositeDefinition(
    "CausalAttentionBackwardKeyEnd", 1, ("width",),
    lambda S: ((("acc", Tuple(Array(S.width, F32), Array(S.width, F32))),), Tuple(_vec(S), _vec(S))), _key_end,
    doc=_key_end.__doc__, refuse=_bwd_refuse)


def _query_end(B, S, parts):
    """A query row's dQ from its parts of key tiles 0..parts-1: buffer x < buffers is +0 plus the parts of tiles x, x + buffers,
    .. in turn by atomics that flush to zero; the buffers are added in turn to +0, and dQ = bf16(sum D^-0.5). A buffer can be
    -0, so the first add is not the identity."""
    zeros = _zeros(B, S.width)
    acc = zeros
    for x in range(min(S.buffers, S.parts)):
        buf = zeros
        for b in range(x, S.parts, S.buffers):
            buf = B.batch(AT.F32AddFtzV4, buf, parts[b], axes=(0, 0))
        acc = B.batch(EW.F32AddV4, acc, buf, axes=(0, 0))
    scaled = B.batch(EW.F32MulV4, acc, _c(B, _scale(S.width)), axes=(0, None))
    return B.batch(GM.F2fpBf16, scaled, axes=(0,))


CausalAttentionBackwardQueryEnd = CompositeDefinition(
    "CausalAttentionBackwardQueryEnd", 1, ("width", "parts", "buffers"),
    lambda S: ((("parts", _rows(S, S.parts, F32)),), _vec(S)), _query_end, doc=_query_end.__doc__, refuse=_bwd_refuse)


def _flash_backward(B, S, do, q, k, v, o, lse):
    T, D, BM, BN = S.keys, S.width, S.query_tile, S.tile
    pre = B.batch(bind(CausalAttentionBackwardRowSum, width=D), do, o, lse, axes=(0, 0, 0))
    columns = Array(BN, Array(BM, BF16))
    parts: list[list] = [[] for _ in range(T)]
    dk, dv = [], []
    for n in range(T // BN):
        keys = slice(n * BN, (n + 1) * BN)
        acc = None
        for m in range(T // BM - 1, n * BN // BM - 1, -1):
            block = slice(m * BM, (m + 1) * BM)
            rows = []
            for r in range(m * BM, (m + 1) * BM):
                row = bind(CausalAttentionBackwardRow, width=D, tile=BN, visible=min(BN, r - n * BN + 1))
                rows.append(B.call(row, q[r], k[keys], v[keys], do[r], pre[r][0], pre[r][1]))
                parts[r].append(rows[-1][2])
            p, ds = (Coll(columns, concat([y[f][c].refs for c in range(BN) for y in rows])) for f in (0, 1))
            if acc is None:
                acc = B.batch(bind(CausalAttentionBackwardKey, width=D, query_tile=BM, first=True), p, ds, do[block], q[block],
                              axes=(0, 0, None, None))
            else:
                acc = B.batch(bind(CausalAttentionBackwardKey, width=D, query_tile=BM, first=False), p, ds, do[block],
                              q[block], acc, axes=(0, 0, None, None, 0))
        out = B.batch(bind(CausalAttentionBackwardKeyEnd, width=D), acc, axes=(0,))
        L = BF16.leaves
        dk.append(strided_view(out, 0, L * D, 2 * L * D, 1, L * BN * D))
        dv.append(strided_view(out, L * D, L * D, 2 * L * D, 1, L * BN * D))
    dq = [B.call(bind(CausalAttentionBackwardQueryEnd, width=D, parts=len(ps), buffers=S.buffers), array_of(ps)).refs
          for ps in parts]
    rows_t = _rows(S, T)
    return tuple_of(Coll(rows_t, concat(dq)), Coll(rows_t, concat(dk)), Coll(rows_t, concat(dv)))


# --- eager: torch's softmax kernels and the attention rows ---------------------------------------------------------------

_NAN = fp.F32_NAN_PTX


def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=_NAN)


def _mul(C, a, b):
    return fp.f32_mul(C, a, b, nan_word=_NAN)


def _bf16(C, x):
    return fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)


def _bf16_add(C, a, b):
    return _bf16(C, _add(C, fp.bf16_to_f32(a), fp.bf16_to_f32(b)))


def _expf(C, x):
    f, L = nv_expf_in(C, x)
    return nv_expf_out(C, mufu_ex2(C, f), L)


def _lanes(xs, pad):
    """A row of N in a warp of min(P, 32) lanes, P the least power of two >= N: lane l holds x_{l + i lanes}, ``pad`` past N."""
    p = 1 << (len(xs) - 1).bit_length()
    ws = min(p, 32)
    return [[xs[l + i * ws] if l + i * ws < len(xs) else const_bits(pad, 32) for i in range(p // ws)] for l in range(ws)]


def _tree_sum(C, s):
    """The butterfly's sum, as lane 0 makes it: lane l's word and lane l + h's, h = lanes / 2 .. 1."""
    while len(s) > 1:
        h = len(s) // 2
        s = [_add(C, s[l], s[l + h]) for l in range(h)]
    return s[0]


def _lane_sums(C, lanes):
    sums = []
    for e in lanes:
        s = fp.f32_const(0)
        for v in e:
            s = _add(C, s, v)
        sums.append(s)
    return _tree_sum(C, sums)


def softmax_gates(C, xs):
    """`softmax_warp_forward`: each lane's max folds ``m > e ? m : e`` from its first element, the xor butterfly ``a < b ? b :
    a`` with a its own, so each lane keeps its own max; e = expf(x - m); the sums from +0 per lane, then the butterfly; out
    ``sum == 0 ? qNaN : e / sum``."""
    el = _lanes(xs, NEG_INF)
    m = []
    for e in el:
        v = e[0]
        for x in e[1:]:
            v = mux(C, f32_gt(C, v, x)[0], v, x)
        m.append(v)
    off = len(m) // 2
    while off:
        m = [mux(C, f32_gt(C, m[l ^ off], m[l])[0], m[l ^ off], m[l]) for l in range(len(m))]
        off //= 2
    ex = [[_expf(C, _add(C, x, fp.f32_neg(m[l]))) for x in e] for l, e in enumerate(el)]
    total = _lane_sums(C, ex)
    zero = NOT(or_reduce(C, total[:31]))
    ws = len(el)
    return [mux(C, zero, const_bits(QNAN, 32), fp.f32_div(C, ex[j % ws][j // ws], total, nan_word=_NAN))
            for j in range(len(xs))]


def softmax_backward_gates(C, gs, ys):
    """`_softmax_backward_data`: tmp = g y, the sums from +0 per lane (padded with +0), the butterfly, then fma(-y, sum, tmp)."""
    tmp = [_mul(C, g, y) for g, y in zip(gs, ys, strict=True)]
    total = _lane_sums(C, _lanes(tmp, 0))
    return [fp.f32_fma(C, fp.f32_neg(y), total, t, nan_word=_NAN) for y, t in zip(ys, tmp)]


def softmax_row_gates(C, D, ss, n):
    """bf16(s D^-0.5), the bf16 mask add (+0 below n, finfo(bf16).min from n), the softmax in f32, and its bf16 copy."""
    sc = fp.f32_const(_scale(D))
    xs = []
    for j, s in enumerate(ss):
        a = _bf16(C, _mul(C, fp.bf16_to_f32(s), sc))
        mask = mux(C, gt_u(C, n, const_bits(j, len(n))), const_bits(0, 16), const_bits(BF16_MIN, 16))
        xs.append(fp.bf16_to_f32(_bf16_add(C, a, mask)))
    y = softmax_gates(C, xs)
    return y + [_bf16(C, v) for v in y]


def softmax_row_backward_gates(C, D, dps, ys):
    """The softmax backward of f32(dp) and the saved row, F2FP, then bf16(f32(.) D^-0.5): the score's gradient."""
    sc = fp.f32_const(_scale(D))
    gi = softmax_backward_gates(C, [fp.bf16_to_f32(d) for d in dps], ys)
    return [_bf16(C, _mul(C, fp.bf16_to_f32(_bf16(C, v)), sc)) for v in gi]


def head_sum_gates(C, R, D, gs):
    """Reduce.cuh's thread fold of each word's R inputs: four f32 accumulators from +0, input i into i mod 4, then ((a0 + a1)
    + a2) + a3, one F2FP."""
    out = []
    for i in range(D):
        acc = [fp.f32_const(0)] * 4
        for r in range(R):
            acc[r % 4] = _add(C, acc[r % 4], fp.bf16_to_f32(gs[r * D + i]))
        total = acc[0]
        for a in acc[1:]:
            total = _add(C, total, a)
        out.append(_bf16(C, total))
    return out


def _range(name: str, v, lo: int, hi: int, even: bool = False) -> str | None:
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi or (even and v % 2)):
        return f"{name} = {v!r} is outside {lo}..{hi}{' and even' if even else ''}"
    return None


def _refuse_ranges(**ranges):
    return lambda b: next((r for k, a in ranges.items() if (r := _range(k, b.get(k), *a))), None)


def _checked(refuse, S, *names):
    if r := refuse({k: getattr(S, k) for k in names}):
        raise ValueError(r)


_SOFTMAX = _refuse_ranges(width=(1, MAX_FORWARD))
_SOFTMAX_BACKWARD = _refuse_ranges(width=(1, MAX_BACKWARD))
_ROW = _refuse_ranges(keys=(1, MAX_FORWARD), width=(2, 1 << 16, True))
_ROW_BACKWARD = _refuse_ranges(keys=(1, MAX_BACKWARD), width=(2, 1 << 16, True))
_HEAD_SUM = _refuse_ranges(repeats=(2, MAX_REPEATS), width=(1, 1 << 20))
_POSITION = Ports(params={"n": In(kind="position")})


def _softmax_signature(S):
    _checked(_SOFTMAX, S, "width")
    return (("x", Array(S.width, F32)),), Array(S.width, F32)


def _softmax_backward_signature(S):
    _checked(_SOFTMAX_BACKWARD, S, "width")
    return (("g", Array(S.width, F32)), ("y", Array(S.width, F32))), Array(S.width, F32)


def _softmax_row_signature(S):
    _checked(_ROW, S, "keys", "width")
    return (("s", Array(S.keys, BF16)), ("n", U16)), Tuple(Array(S.keys, F32), Array(S.keys, BF16))


def _softmax_row_backward_signature(S):
    _checked(_ROW_BACKWARD, S, "keys", "width")
    return (("dp", Array(S.keys, BF16)), ("y", Array(S.keys, F32))), Array(S.keys, BF16)


def _head_sum_signature(S):
    _checked(_HEAD_SUM, S, "repeats", "width")
    return (("g", Array(S.repeats, Array(S.width, BF16))),), Array(S.width, BF16)


SoftmaxWarp = EW.specialized(
    "SoftmaxWarp", 1, ("width",), lambda S: lambda C, *xs: softmax_gates(C, xs), _softmax_signature,
    doc="torch's softmax_warp_forward on an f32 row: " + softmax_gates.__doc__, refuse=_SOFTMAX)
SoftmaxWarpBackward = EW.specialized(
    "SoftmaxWarpBackward", 1, ("width",), lambda S: lambda C, *w: softmax_backward_gates(C, w[:S.width], w[S.width:]),
    _softmax_backward_signature, doc="torch's softmax_warp_backward on an f32 row: " + softmax_backward_gates.__doc__,
    refuse=_SOFTMAX_BACKWARD)
CausalAttentionSoftmaxRow = EW.specialized(
    "CausalAttentionSoftmaxRow", 1, ("keys", "width"), lambda S: lambda C, *w: softmax_row_gates(C, S.width, w[:-1], w[-1]),
    _softmax_row_signature, doc="An eager row (row i sees n keys): " + softmax_row_gates.__doc__, refuse=_ROW, ports=_POSITION)
CausalAttentionBackwardSoftmaxRow = EW.specialized(
    "CausalAttentionBackwardSoftmaxRow", 1, ("keys", "width"),
    lambda S: lambda C, *w: softmax_row_backward_gates(C, S.width, w[:S.keys], w[S.keys:]), _softmax_row_backward_signature,
    doc=softmax_row_backward_gates.__doc__, refuse=_ROW_BACKWARD)
CausalAttentionBackwardHeadSum = EW.specialized(
    "CausalAttentionBackwardHeadSum", 1, ("repeats", "width"),
    lambda S: lambda C, *w: head_sum_gates(C, S.repeats, S.width, w), _head_sum_signature,
    doc="The sum of the gradients of a KV head's repeats query heads: " + head_sum_gates.__doc__, refuse=_HEAD_SUM)


# --- eager: the attention of one sequence ----------------------------------------------------------------------------------

def _transposes(B, x: Coll, R: int, C: int, bases, stride: int) -> list[Coll]:
    """The R x C matrices of bf16 words in x at word offsets ``bases``, each row ``stride`` words past the last, as their C x R
    transposes, by `Transpose_v1` tiles of at most TRANSPOSE_TILE square: one batch a tile shape."""
    L, T = BF16.leaves, TRANSPOSE_TILE
    rows = [(r, min(T, R - r)) for r in range(0, R, T)]
    cols = [(c, min(T, C - c)) for c in range(0, C, T)]
    out = {}
    for rn, cn in sorted({(rn, cn) for _, rn in rows for _, cn in cols}):
        at = [(m, r, c) for m in range(len(bases)) for r, n in rows for c, k in cols if (n, k) == (rn, cn)]
        tiles = Coll(Array(len(at), Array(rn, Array(cn, BF16))), concat(
            [strided_view(x, L * (bases[m] + r * stride + c), L * cn, L * stride, 1, L * rn * cn) for m, r, c in at]))
        y = B.batch(bind(Transpose, R=rn, C=cn), tiles, axes=(0,))
        out.update({k: y[i] for i, k in enumerate(at)})
    return [Coll(Array(C, Array(R, BF16)), concat([out[(m, r, j - j % T)][j % T].refs for j in range(C) for r, _ in rows]))
            for m in range(len(bases))]


def _bmm(op: str, heads: int, N: int, D: int) -> Any:
    """torch.bmm ``op``'s row over the heads at N tokens: `BatchedGemm_v2{heads, K, N}` on the training k16 step."""
    k, n = CB.TRAIN_BMM[op][2](N, D)
    return bind(CB.BatchedGemm, B=heads, K=k, N=n, DOT=CB.TRAIN_DOT)


def _heads(x: Coll, N: int, NH: int, KVH: int, D: int) -> Coll:
    """Each query head's N rows of D words in x (N rows of KVH heads): head h reads KV head h // (NH / KVH)."""
    L, R = BF16.leaves, NH // KVH
    return Coll(Array(NH, Array(N, Array(D, BF16))),
                concat([strided_view(x, L * (h // R) * D, L * D, L * KVH * D, 1, L * N * D) for h in range(NH)]))


def _stack(ms: list[Coll], picks) -> Coll:
    picks = list(picks)
    return Coll(Array(len(picks), ms[0].type), concat([ms[g].refs for g in picks]))


def _rows_of(ms: list[Coll]) -> Coll:
    """For each row index j, row j of each matrix of ms."""
    t = ms[0].type
    return Coll(Array(t.n, Array(len(ms), t.elem)), concat([m[j].refs for j in range(t.n) for m in ms]))


def _sum_heads(B, g: Coll, N: int, KVH: int, R: int, D: int) -> Coll:
    if R == 1:
        return g.reshape(Array(N, Array(KVH * D, BF16)))
    return B.batch(bind(CausalAttentionBackwardHeadSum, repeats=R, width=D),
                   g.reshape(Array(N * KVH, Array(R, Array(D, BF16)))), axes=(0,)).reshape(Array(N, Array(KVH * D, BF16)))


def _eager(B, S, q, k, v, n):
    N, NH, KVH, D = S.keys, S.heads, S.kv_heads, S.width
    R = NH // KVH
    s = B.batch(_bmm("qk", NH, N, D), q.reshape(Array(N, Array(NH, Array(D, BF16)))), _heads(k, N, NH, KVH, D), axes=(0, None))
    ns = Coll(Array(N * NH, U16), concat([n[i].refs for i in range(N) for _ in range(NH)]))
    sm = B.batch(bind(CausalAttentionSoftmaxRow, keys=N, width=D), s.reshape(Array(N * NH, Array(N, BF16))), ns, axes=(0, 0))
    F, H = F32.leaves * N, BF16.leaves * N
    y = Coll(Array(N, Array(NH, Array(N, F32))), strided_view(sm, 0, F, F + H, 1, N * NH * F))
    p = Coll(Array(N, Array(NH, Array(N, BF16))), strided_view(sm, F, H, F + H, 1, N * NH * H))
    vt = _transposes(B, v, N, D, [g * D for g in range(KVH)], KVH * D)
    o = B.batch(_bmm("pv", NH, N, D), p, _stack(vt, [h // R for h in range(NH)]), axes=(0, None))
    return tuple_of(o.reshape(Array(N, Array(NH * D, BF16))), y, p)


def _eager_backward(B, S, do, q, k, v, y, p):
    N, NH, KVH, D = S.keys, S.heads, S.kv_heads, S.width
    R = NH // KVH
    dp = B.batch(_bmm("dp", NH, N, D), do.reshape(Array(N, Array(NH, Array(D, BF16)))), _heads(v, N, NH, KVH, D), axes=(0, None))
    ds = B.batch(bind(CausalAttentionBackwardSoftmaxRow, keys=N, width=D), dp.reshape(Array(N * NH, Array(N, BF16))),
                 y.reshape(Array(N * NH, Array(N, F32))), axes=(0, 0))
    by_head, qh, kvh = [h * N for h in range(NH)], [h * D for h in range(NH)], [g * D for g in range(KVH)]
    dv = B.batch(_bmm("dv", NH, N, D), _rows_of(_transposes(B, p, N, N, by_head, NH * N)),
                 _stack(_transposes(B, do, N, D, qh, NH * D), range(NH)), axes=(0, None))
    dq = B.batch(_bmm("dq", NH, N, D), ds.reshape(Array(N, Array(NH, Array(N, BF16)))),
                 _stack(_transposes(B, k, N, D, kvh, KVH * D), [h // R for h in range(NH)]), axes=(0, None))
    dk = B.batch(_bmm("dk", NH, N, D), _rows_of(_transposes(B, ds, N, N, by_head, NH * N)),
                 _stack(_transposes(B, q, N, D, qh, NH * D), range(NH)), axes=(0, None))
    return tuple_of(dq.reshape(Array(N, Array(NH * D, BF16))), _sum_heads(B, dk, N, KVH, R, D), _sum_heads(B, dv, N, KVH, R, D))


# --- the operations --------------------------------------------------------------------------------------------------------

def _refuse(b: dict, backward: bool) -> str | None:
    routine = b.get("routine")
    if routine is not None and routine not in ROUTINES:
        return f"routine = {routine!r}: one of {ROUTINES}"
    keys, heads, kv_heads, width = (b.get(n) for n in ("keys", "heads", "kv_heads", "width"))
    if routine == "flash_attention_2":
        if (heads, kv_heads) not in ((1, 1), (None, None), (1, None), (None, 1)):
            return f"heads = {heads}, kv_heads = {kv_heads}: flash_attention_2 is one head (1 and 1)"
        tile = b.get("tile")
        if keys is not None and tile is not None and (keys < tile or keys % tile):
            return f"keys = {keys}: whole tiles of {tile}"
        if not backward and b.get("split") and keys is not None and tile is not None and keys != SPLITS * tile:
            return f"keys = {keys}: the split forward is {SPLITS} splits of one tile of {tile}"
        return _bwd_refuse(b) if backward else _flash_refuse(b)
    if routine == "eager":
        extra = [n for n in (("query_tile", "tile", "buffers") if backward else ("tile", "split")) if b.get(n) is not None]
        if extra:
            return f"{', '.join(extra)}: None under eager"
        r = _range("keys", keys, 16, MAX_BACKWARD if backward else MAX_FORWARD) or _range("heads", heads, 1, 1 << 10) or \
            _range("kv_heads", kv_heads, 1, 1 << 10) or _range("width", width, 16, 1 << 16)
        if r:
            return r
        for name, n in (("keys", keys), ("width", width)):
            if n is not None and n % 16:
                return f"{name} = {n}: a multiple of 16, the bmm's k16 step"
        if heads is not None and kv_heads is not None and (heads % kv_heads or heads // kv_heads > MAX_REPEATS):
            return f"heads = {heads}: 1 to {MAX_REPEATS} times kv_heads = {kv_heads}"
    return None


def _forward_signature(S):
    if r := _refuse({k: getattr(S, k) for k in _FORWARD}, False):
        raise ValueError(f"CausalAttention: {r}")
    N, D = S.keys, S.width
    q, kv = Array(N, Array(S.heads * D, BF16)), Array(N, Array(S.kv_heads * D, BF16))
    if S.routine == "flash_attention_2":
        return (("q", q), ("k", kv), ("v", kv)), Tuple(q, Array(N, F32))
    return ((("q", q), ("k", kv), ("v", kv), ("n", Array(N, U16))),
            Tuple(q, Array(N, Array(S.heads, Array(N, F32))), Array(N, Array(S.heads, Array(N, BF16)))))


def _forward(B, S, *args):
    return _flash(B, S, *args) if S.routine == "flash_attention_2" else _eager(B, S, *args)


def _backward_signature(S):
    if r := _refuse({k: getattr(S, k) for k in _BACKWARD}, True):
        raise ValueError(f"CausalAttentionBackward: {r}")
    N, D = S.keys, S.width
    q, kv = Array(N, Array(S.heads * D, BF16)), Array(N, Array(S.kv_heads * D, BF16))
    if S.routine == "flash_attention_2":
        return (("do", q), ("q", q), ("k", kv), ("v", kv), ("o", q), ("lse", Array(N, F32))), Tuple(q, kv, kv)
    y, p = Array(N, Array(S.heads, Array(N, F32))), Array(N, Array(S.heads, Array(N, BF16)))
    return (("do", q), ("q", q), ("k", kv), ("v", kv), ("y", y), ("p", p)), Tuple(q, kv, kv)


def _backward(B, S, *args):
    return _flash_backward(B, S, *args) if S.routine == "flash_attention_2" else _eager_backward(B, S, *args)


_FORWARD = ("routine", "keys", "heads", "kv_heads", "width", "tile", "split")
_BACKWARD = ("routine", "keys", "heads", "kv_heads", "width", "query_tile", "tile", "buffers")

CausalAttention = CompositeDefinition(
    "CausalAttention", 1, _FORWARD, _forward_signature, _forward,
    doc="Causal self-attention of one head (flash_attention_2) or one sequence's heads (eager), forward: O and what the "
        "backward reads",
    refuse=lambda b: _refuse(b, False), ports=lambda S: _POSITION if S.routine == "eager" else None)
CausalAttentionBackward = CompositeDefinition(
    "CausalAttentionBackward", 1, _BACKWARD, _backward_signature, _backward,
    doc="CausalAttention_v1's backward from dO: dQ, dK and dV", refuse=lambda b: _refuse(b, True))


# --- the launch rule -------------------------------------------------------------------------------------------------------

#: the traced operations and the Definition each binds
OPERATIONS = {"aten._scaled_dot_product_flash_attention": CausalAttention,
              "aten._scaled_dot_product_flash_attention_backward": CausalAttentionBackward}


def launch(operation: str, shape: tuple[int, int, int, int], dtype: str, *, causal: bool, dropout: float,
           scale: float | None, sms: int, deterministic: bool = False) -> tuple[Any, dict]:
    """The Definition and the statics of one head of a traced flash attention call on q of ``shape`` [B, H, T, D] (the
    launch batches B H of it), on a card of ``sms`` SMs. The forward runs four splits of one tile of T / 4 keys where its B H T /
    128 tiles fill less than 0.8 of the SMs, else unsplit over tiles of 128; the backward walks query tiles of 64 under key
    tiles of 128 into ceil(sms / (B H)) dQ buffers (at most T / 128) and needs deterministic algorithms. ValueError where the
    kernels' choice is not known: another head width than 64, a non-causal call, dropout, another scale, another dtype, and a
    split forward at T other than 1,024."""
    if operation not in OPERATIONS:
        raise ValueError(f"{operation}: one of {sorted(OPERATIONS)}")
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
    common = {"routine": "flash_attention_2", "keys": T, "heads": 1, "kv_heads": 1, "width": D}
    if operation.endswith("_backward"):
        if not deterministic:
            raise ValueError("the backward adds a row's dQ parts in scheduling order without deterministic algorithms")
        return CausalAttentionBackward, {**common, "query_tile": 64, "tile": 128,
                                         "buffers": min(-(-sms // (B * H)), T // 128)}
    if B * H * T // 128 >= 0.8 * sms:
        return CausalAttention, {**common, "tile": 128, "split": None}
    if T != 1024:
        raise ValueError(f"T = {T}: the split forward's choice is known at T = 1,024")
    return CausalAttention, {**common, "tile": T // SPLITS, "split": (SPLITS, 1)}
