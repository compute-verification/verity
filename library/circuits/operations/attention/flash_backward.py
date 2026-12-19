"""The backward of `flash.FlashAttentionHead`: one head's causal attention without flush to zero, from dO.

    FlashAttentionBackward_v1{keys, width, query_tile, tile, buffers}
        (do, q, k, v, o: keys x width bf16, lse: keys f32) -> (dq, dk, dv: keys x width bf16)

torch's FlashAttention-2 backward (`aten._scaled_dot_product_flash_attention_backward`, causal, scale width^-0.5) under
deterministic algorithms, built without fast math. It recomputes P from the LSE: per key tile of ``tile`` keys, the query
tiles of ``query_tile`` rows from the last down to the key tile's first; each row's dP sum and scaled LSE
(`FlashAttentionBackwardRowSum_v1`), each row against the key tile (`FlashAttentionBackwardRow_v1`: P, dS and its dQ part), each
key through the query tile (`FlashAttentionBackwardKey_v1`) and after the last (`FlashAttentionBackwardKeyEnd_v1`). A row's dQ
parts are added into ``buffers`` buffers by atomics that flush to zero and then in turn (`FlashAttentionBackwardQueryEnd_v1`).
`launch` binds the statics; the reference is `flash_backward_reference`.
"""
from __future__ import annotations

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import gemm as BG
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.refs import Coll, array_of, concat, strided_view, tuple_of
from verity.circuits.types import Array, Tuple

from operations.attention.flash import LOG2E, NEG_INF, head_scale, transpose_tile, word, zeros32
from operations.attention.sparse_mla import scale_log2_bits
from operations.math import libdevice as LD

__all__ = ["FlashAttentionBackward", "FlashAttentionBackwardKey", "FlashAttentionBackwardKeyEnd",
           "FlashAttentionBackwardQueryEnd", "FlashAttentionBackwardRow", "FlashAttentionBackwardRowSum", "launch"]

BF16 = Array(16, BL.BIT)
F32 = Array(32, BL.BIT)
A16 = Array(16, BF16)
_EX2 = bind(LD.Exp2F32, routine="ex2_approx")


def _steps(B, acc: Coll, a: Coll, b: Coll, D: int) -> Coll:
    """acc[d] += sum_i a[i] b[i][d] by k16 steps over i in turn: a is n bf16 words, b n rows of D."""
    for s in range(a.type.n // 16):
        acc = B.batch(BG.HopperBF16WgmmaDot16, acc, Coll(A16, a[16 * s:16 * s + 16].refs),
                      transpose_tile(b[16 * s:16 * s + 16], D), axes=(0, None, 0))
    return acc


def _multiple(name: str, n, multiple: int) -> str | None:
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < multiple or n % multiple):
        return f"{name} = {n!r}: a positive multiple of {multiple}"
    return None


def _refuse(b: dict) -> str | None:
    keys, D, BM, BN, visible = (b.get(n) for n in ("keys", "width", "query_tile", "tile", "visible"))
    for r in (_multiple("width", D, 32), _multiple("query_tile", BM, 16), _multiple("tile", BN, 16)):
        if r:
            return r
    if BM is not None and BN is not None and BN % BM:
        return f"tile = {BN}: a key tile starts at a query tile (a multiple of query_tile = {BM})"
    if visible is not None and BN is not None and not 1 <= visible <= BN:
        return f"visible = {visible}: a row of a visited tile sees 1 to tile = {BN} of its keys"
    if keys is not None and BN is not None and (keys < BN or keys % BN):
        return f"keys = {keys}: whole tiles of {BN}"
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
    W = 64 if D % 64 == 0 else 32
    x = []
    for t in range(W // 8):
        acc = None
        dims = [page * W + 8 * t + e for page in range(D // W) for e in range(8)]
        for d in (dims[1], dims[0], *dims[2:]):
            a, b = B.call(SC.Bf16ToF32, do[d]), B.call(SC.Bf16ToF32, o[d])
            acc = B.call(EW.F32MulV4, a, b) if acc is None else B.call(EW.F32FmaV4, a, b, acc)
        x.append(acc)
    while len(x) > 1:
        half = len(x) // 2
        x = [B.call(EW.F32AddV4, x[t], x[t + half]) for t in range(half)]
    return tuple_of(x[0], B.call(EW.F32MulV4, B.call(BA.GuardNegInfZero, lse), word(B, LOG2E)))


FlashAttentionBackwardRowSum = CompositeDefinition(
    "FlashAttentionBackwardRowSum", 1, ("width",),
    lambda S: ((("do", _vec(S)), ("o", _vec(S)), ("lse", F32)), Tuple(F32, F32)), _row_sum, doc=_row_sum.__doc__,
    refuse=_refuse)


def _row(B, S, q, k, v, do, dpsum, ms):
    """A query row against a key tile whose keys 0..visible-1 it sees: P = ex2(s L - ms) and dS = P (dP - dPsum) of the tile's
    keys in bf16 (a masked key's P from -inf, its dP computed too), and the row's dQ part, tile / 16 k16 steps of dS and the keys
    from +0."""
    D, BN, NVIS = S.width, S.tile, S.visible
    L = word(B, scale_log2_bits(D ** -0.5))
    dot = bind(BG.DotBf16, K=D, DOT=BG.HopperBF16WgmmaDot16)
    minus_ms, minus_dpsum = B.call(SC.F32Neg, ms), B.call(SC.F32Neg, dpsum)
    if NVIS < BN:
        masked = B.call(_EX2, B.call(EW.F32AddV4, word(B, NEG_INF), minus_ms))
        masked16 = B.call(BG.F2fpBf16, masked)
    pb, dsb = [], []
    for c in range(BN):
        if c < NVIS:
            p = B.call(_EX2, B.call(EW.F32AddV4, B.call(EW.F32MulV4, B.call(dot, q, k[c]), L), minus_ms))
        pb.append(B.call(BG.F2fpBf16, p) if c < NVIS else masked16)
        dp = B.call(EW.F32AddV4, B.call(dot, do, v[c]), minus_dpsum)
        dsb.append(B.call(BG.F2fpBf16, B.call(EW.F32MulV4, p if c < NVIS else masked, dp)))
    ds = array_of(dsb)
    return tuple_of(array_of(pb), ds, _steps(B, zeros32(B, D), ds, k, D))


FlashAttentionBackwardRow = CompositeDefinition(
    "FlashAttentionBackwardRow", 1, ("width", "tile", "visible"),
    lambda S: ((("q", _vec(S)), ("k", _rows(S, S.tile)), ("v", _rows(S, S.tile)), ("do", _vec(S)), ("dpsum", F32),
                ("ms", F32)), Tuple(Array(S.tile, BF16), Array(S.tile, BF16), Array(S.width, F32))),
    _row, doc=_row.__doc__, refuse=_refuse)


def _key_signature(S):
    col, acc = Array(S.query_tile, BF16), Tuple(Array(S.width, F32), Array(S.width, F32))
    params = (("p", col), ("ds", col), ("do", _rows(S, S.query_tile)), ("q", _rows(S, S.query_tile)))
    return (params if S.first else params + (("acc", acc),)), acc


def _key(B, S, p, ds, do, q, acc=None):
    """A key through a query tile, its column p of P and ds of dS: (dV, dK) += (sum_i p_i dO_i, sum_i ds_i q_i), query_tile / 16
    k16 steps each over the tile's rows in turn, from +0 in its thread block's first query tile."""
    if S.first:
        zeros = zeros32(B, S.width)
        return tuple_of(_steps(B, zeros, p, do, S.width), _steps(B, zeros, ds, q, S.width))
    return tuple_of(_steps(B, acc[0], p, do, S.width), _steps(B, acc[1], ds, q, S.width))


FlashAttentionBackwardKey = CompositeDefinition(
    "FlashAttentionBackwardKey", 1, ("width", "query_tile", "first"), _key_signature, _key, doc=_key.__doc__, refuse=_refuse)


def _key_end(B, S, acc):
    """A key's (dV, dK) accumulators after its last query tile -> (dK, dV): dK = bf16(dK D^-0.5), dV = bf16(dV)."""
    scaled = B.batch(EW.F32MulV4, acc[1], word(B, head_scale(S.width)), axes=(0, None))
    return tuple_of(B.batch(BG.F2fpBf16, scaled, axes=(0,)), B.batch(BG.F2fpBf16, acc[0], axes=(0,)))


FlashAttentionBackwardKeyEnd = CompositeDefinition(
    "FlashAttentionBackwardKeyEnd", 1, ("width",),
    lambda S: ((("acc", Tuple(Array(S.width, F32), Array(S.width, F32))),), Tuple(_vec(S), _vec(S))), _key_end,
    doc=_key_end.__doc__, refuse=_refuse)


def _query_end(B, S, parts):
    """A query row's dQ from its parts of key tiles 0..parts-1: buffer x < buffers is +0 plus the parts of tiles x, x + buffers,
    .. in turn by atomics that flush to zero; the buffers are added in turn to +0, and dQ = bf16(sum D^-0.5). A buffer can be
    -0, so the first add is not the identity."""
    zeros = zeros32(B, S.width)
    acc = zeros
    for x in range(min(S.buffers, S.parts)):
        buf = zeros
        for b in range(x, S.parts, S.buffers):
            buf = B.batch(BA.F32AddFtzV4, buf, parts[b], axes=(0, 0))
        acc = B.batch(EW.F32AddV4, acc, buf, axes=(0, 0))
    scaled = B.batch(EW.F32MulV4, acc, word(B, head_scale(S.width)), axes=(0, None))
    return B.batch(BG.F2fpBf16, scaled, axes=(0,))


FlashAttentionBackwardQueryEnd = CompositeDefinition(
    "FlashAttentionBackwardQueryEnd", 1, ("width", "parts", "buffers"),
    lambda S: ((("parts", _rows(S, S.parts, F32)),), _vec(S)), _query_end, doc=_query_end.__doc__, refuse=_refuse)


def _backward(B, S, do, q, k, v, o, lse):
    T, D, BM, BN = S.keys, S.width, S.query_tile, S.tile
    pre = B.batch(bind(FlashAttentionBackwardRowSum, width=D), do, o, lse, axes=(0, 0, 0))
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
                row = bind(FlashAttentionBackwardRow, width=D, tile=BN, visible=min(BN, r - n * BN + 1))
                rows.append(B.call(row, q[r], k[keys], v[keys], do[r], pre[r][0], pre[r][1]))
                parts[r].append(rows[-1][2])
            p, ds = (Coll(columns, concat([y[f][c].refs for c in range(BN) for y in rows])) for f in (0, 1))
            if acc is None:
                acc = B.batch(bind(FlashAttentionBackwardKey, width=D, query_tile=BM, first=True), p, ds, do[block], q[block],
                              axes=(0, 0, None, None))
            else:
                acc = B.batch(bind(FlashAttentionBackwardKey, width=D, query_tile=BM, first=False), p, ds, do[block], q[block],
                              acc, axes=(0, 0, None, None, 0))
        out = B.batch(bind(FlashAttentionBackwardKeyEnd, width=D), acc, axes=(0,))
        L = BF16.leaves
        dk.append(strided_view(out, 0, L * D, 2 * L * D, 1, L * BN * D))
        dv.append(strided_view(out, L * D, L * D, 2 * L * D, 1, L * BN * D))
    dq = [B.call(bind(FlashAttentionBackwardQueryEnd, width=D, parts=len(ps), buffers=S.buffers), array_of(ps)).refs
          for ps in parts]
    rows_t = _rows(S, T)
    return tuple_of(Coll(rows_t, concat(dq)), Coll(rows_t, concat(dk)), Coll(rows_t, concat(dv)))


def _signature(S):
    if r := _refuse({k: getattr(S, k) for k in ("keys", "width", "query_tile", "tile", "buffers")}):
        raise ValueError(f"FlashAttentionBackward: {r}")
    rows = _rows(S, S.keys)
    params = (("do", rows), ("q", rows), ("k", rows), ("v", rows), ("o", rows), ("lse", Array(S.keys, F32)))
    return params, Tuple(rows, rows, rows)


FlashAttentionBackward = CompositeDefinition(
    "FlashAttentionBackward", 1, ("keys", "width", "query_tile", "tile", "buffers"), _signature, _backward,
    doc="FlashAttentionHead_v1's backward from dO: dQ, dK and dV", refuse=_refuse)


def launch(shape: tuple[int, int, int, int], dtype: str, *, causal: bool, dropout: float, scale: float | None, sms: int,
           deterministic: bool) -> dict:
    """`FlashAttentionBackward_v1`'s statics for a traced ``aten._scaled_dot_product_flash_attention_backward`` on q of ``shape``
    [B, H, T, D] (a batch of B H heads) on a card of ``sms`` SMs: query tiles of 64 under key tiles of 128 into ceil(sms / (B H))
    dQ buffers, at most T / 128. ValueError without deterministic algorithms (the atomics then add in scheduling order), and at
    another head width than 64, a non-causal call, dropout, another scale or another dtype."""
    B, H, T, D = shape
    if not deterministic:
        raise ValueError("without deterministic algorithms a row's dQ parts are added in scheduling order")
    if dtype != "bfloat16" or D != 64 or not causal or dropout or T % 128:
        raise ValueError(f"{dtype} [B, H, T, D] = {list(shape)}, causal {causal}, dropout {dropout}: the kernels' are bf16, "
                         "D = 64, causal, no dropout, whole tiles of 128")
    if scale is not None and np.float32(scale) != np.float32(D ** -0.5):
        raise ValueError(f"scale {scale}: the default, D^-0.5")
    return {"keys": T, "width": D, "query_tile": 64, "tile": 128, "buffers": min(-(-sms // (B * H)), T // 128)}
