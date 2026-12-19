"""`mla_decode.MlaDecode`'s reference on words: the decode's steps on the word operations, head by head."""
from __future__ import annotations

import numpy as np
from verity.circuits.kernels.tc import group_sum_total_batch
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as MU
from verity.circuits.ops import prims as P
from verity.circuits.ops import scalar as SC
from verity.circuits.silicon.total import HOPPER_BF16_WGMMA_K16

from operations.attention.mla_decode import F_MAX_INIT, F_NINF, F_ONE, F_PINF, L2E, TRITON_TILE
from operations.math import arrays as A
from operations.math import float as MF
from operations.math import libdevice_words as LW
from operations.math.words import word

add, mul, fma, div = W.F32AddV2.evaluate, W.F32MulV2.evaluate, W.F32FmaV2.evaluate, W.F32DivV2.evaluate
fmax, eq, sel, bsel = SC.F32Fmaxf.evaluate, SC.F32Eq.evaluate, SC.SelectF32.evaluate, SC.SelectBf16.evaluate
ex2f, log2f, rcp1 = LW.nv_exp2f, LW.nv_log2f, LW.fdividef_reciprocal
cvt, guard, e4m3, bmul = P.F2fpBf16.evaluate, W.GuardNegInfZero.evaluate, P.E4m3ToF32.evaluate, W.Bf16MulBf16.evaluate
e8m0 = word(MF.ConvertE8m0ToBf16, routine="cuda").evaluate


def shl(x: int) -> int:
    """A UE8M0 scale byte as the bf16 word the prefill gather multiplies by: 2^(x - 127), +0 for 0, +inf for 0xFF."""
    return (x & 0xFF) << 7


def neg(x: int) -> int:
    return x ^ 0x80000000


def stage(nope, scales, rope, valid: int, group_size: int, f32_scales: bool = False) -> list[int]:
    scale_of = (lambda x: cvt(int(x))) if f32_scales else (lambda x: e8m0(int(x)))
    x = [bmul(cvt(e4m3(int(n))), scale_of(scales[d // group_size])) for d, n in enumerate(nope)] + [int(r) for r in rope]
    return [bsel(valid, w, 0) for w in x]


def _split(q, rows, valid, scale: int, tile: int, partial: bool, sink: int | None = None, value_width: int | None = None):
    D = len(q) if value_width is None else value_width
    nm, lanes, o = None, None, None
    for b in range(len(rows) // tile):
        k, kv = rows[b * tile:(b + 1) * tile], valid[b * tile:(b + 1) * tile]
        s = []
        for c in range(tile):
            acc = 0
            for t in range(0, len(q), 16):
                acc = P.HopperBF16WgmmaDot16.evaluate(acc, *q[t:t + 16], *k[c][t:t + 16])
            s.append(sel(kv[c], acc, F_NINF))
        bmax = F_NINF
        for x in s:
            bmax = fmax(bmax, x)
        m_old = F_MAX_INIT if b == 0 else neg(nm)
        nm = neg(fmax(mul(bmax, scale), m_old))
        r = None if b == 0 else ex2f(add(m_old, nm))
        p = [ex2f(fma(x, scale, nm)) for x in s]
        new = []
        for t in range(4):
            cols = [c for c in range(tile) if (c % 8) // 2 == t]
            acc = p[cols[0]]
            for c in cols[1:]:
                acc = add(acc, p[c])
            new.append(acc if b == 0 else fma(lanes[t], r, acc))
        o = [0] * D if b == 0 else [mul(x, r) for x in o]
        pb = [cvt(x) for x in p]
        for k0 in range(0, tile, 16):
            o = [P.HopperBF16WgmmaDot16.evaluate(o[d], *pb[k0:k0 + 16], *[k[k0 + j][d] for j in range(16)]) for d in range(D)]
        lanes = new
    total = add(add(lanes[0], lanes[1]), add(lanes[2], lanes[3]))
    empty = eq(total, 0)
    if not partial:
        weight = sel(empty, 0, rcp1(add(total, ex2f(add(mul(sink, L2E), nm)))))
        return [cvt(mul(x, weight)) for x in o]
    weight = sel(empty, 0, rcp1(total))
    return [mul(x, weight) for x in o], sel(empty, F_NINF, add(log2f(total), neg(nm)))


def _combine(lse: list[int], parts: list[list[int]], sink: int | None) -> list[int]:
    mx = F_NINF
    for x in lse:
        mx = fmax(mx, x)
    mx = guard(mx)
    e = [ex2f(add(x, neg(mx))) for x in lse]
    lanes = []
    for ln in range(32):
        acc = None
        for s in range(ln, len(lse), 32):
            acc = e[s] if acc is None else add(acc, e[s])
        lanes.append(acc)
    while len(lanes) > 1:
        h = len(lanes) // 2
        lanes = [a if b is None else b if a is None else add(a, b) for a, b in zip(lanes[:h], lanes[h:])]
    total = lanes[0]
    g = sel(eq(total, 0), F_PINF, add(log2f(total), mx))
    if sink is not None:
        g_sink = add(g, log2f(add(F_ONE, ex2f(fma(sink, L2E, neg(g))))))
        g_none = sel(eq(sink, F_NINF), F_PINF, mul(sink, L2E))
        g = sel(eq(g, F_PINF), g_none, g_sink)
    ng = neg(g)
    res = [0] * len(parts[0])
    for s, part in enumerate(parts):
        w = ex2f(add(lse[s], ng))
        res = [fma(w, x, r) for x, r in zip(part, res)]
    return [cvt(x) for x in res]


def mla_decode(q, nope, scales, rope, index, lengths, sink, scale: int, *, splits, window: int, group_size: int,
               tile: int) -> np.ndarray:
    """q: heads x D bf16; nope, scales, rope, index: the N rows'; lengths: (window_length[, extra_length]); sink: heads f32."""
    N = splits[-1] * tile
    valid = []
    for r in range(N):
        idx, n, pos = int(index[r]) & 0xFFFFFFFF, int(lengths[0] if r < window else lengths[1]), r if r < window else r - window
        valid.append(int(idx != 0xFFFFFFFF and np.int32(np.uint32(pos)) < np.int32(np.uint32(n))))
    rows = [stage(nope[r], scales[r], rope[r], valid[r], group_size) for r in range(N)]
    out = []
    for h in range(len(q)):
        qh = [int(x) for x in q[h]]
        sp = tuple(splits)
        if len(sp) == 2:
            out.append(_split(qh, rows, valid, scale, tile, False, int(sink[h])))
            continue
        parts = [_split(qh, rows[a * tile:b * tile], valid[a * tile:b * tile], scale, tile, True) for a, b in zip(sp, sp[1:])]
        out.append(_combine([p[1] for p in parts], [p[0] for p in parts], int(sink[h])))
    return np.array(out, dtype=np.uint16)


def mla_decode_v32(q, nope, scales, rope, index, scale: int, *, splits, group_size: int, tile: int) -> np.ndarray:
    """flashmla_v32: q heads x D bf16; nope, scales (f32), rope, index: the rows'. Returns heads x nope_width bf16 words."""
    N, DV = splits[-1] * tile, nope.shape[1]
    valid = [int(int(index[r]) & 0xFFFFFFFF != 0xFFFFFFFF) for r in range(N)]
    rows = [stage(nope[r], scales[r], rope[r], valid[r], group_size, f32_scales=True) for r in range(N)]
    out = []
    for h in range(len(q)):
        qh, sp = [int(x) for x in q[h]], tuple(splits)
        if len(sp) == 2:
            out.append(_split(qh, rows, valid, scale, tile, False, F_NINF, DV))
            continue
        parts = [_split(qh, rows[a * tile:b * tile], valid[a * tile:b * tile], scale, tile, True, None, DV) for a, b in zip(sp, sp[1:])]
        out.append(_combine([p[1] for p in parts], [p[0] for p in parts], None))
    return np.array(out, dtype=np.uint16)


def _tile_step(acc, a, b):
    """One k16 step on every lane: acc (...) f32 words, a and b (..., 16) bf16 words."""
    a, b = np.broadcast_arrays(np.asarray(a, np.uint16), np.asarray(b, np.uint16))
    r, _ = group_sum_total_batch(HOPPER_BF16_WGMMA_K16, np.asarray(acc, A.U32).reshape(-1), a.reshape(-1, 16), b.reshape(-1, 16))
    return r.reshape(np.shape(acc))


def _sub(a, b):
    return A.as_u32(A.as_f32(a) - A.as_f32(b))


def _exp(x):
    """Triton's `tl.exp`: ex2.approx.f32 of RN(x log2(e)), an argument below -126 halved and its result squared."""
    t = A.mul_rn(x, A.U32(L2E))
    small = A.as_f32(t) < np.float32(-126.0)
    y = MU.mufu_ex2_words(np.where(small, A.mul_rn(t, A.U32(0x3F000000)), t), MU.table("ex2"))
    return np.where(small, A.mul_rn(y, y), y).astype(A.U32)


def _div_full(a, b):
    a, b = np.broadcast_arrays(np.asarray(a, A.U32), np.asarray(b, A.U32))
    return A.mul_rn(MU.div_full_scale_a_words(a, b), MU.mufu_rcp_words(MU.div_full_divisor_words(b), MU.table("rcp")))


def _tile_sum(p):
    """A tile's row sum as the kernel's reduction tree takes it: each warp's eight columns, then the four warps."""
    x = A.as_f32(p)
    warps = []
    for w in range(4):
        c = [x[..., 8 * w + j] for j in range(8)]
        warps.append(((c[0] + c[1]) + (c[4] + c[5])) + ((c[2] + c[3]) + (c[6] + c[7])))
    return A.as_u32((warps[0] + warps[2]) + (warps[1] + warps[3]))


def mla_decode_triton(q, kv, scale: int, *, nope_width: int) -> np.ndarray:
    """triton: q heads x (DL + DR), kv keys x (DL + DR) bf16 words, one split. Returns heads x DL bf16 words."""
    q, kv = np.asarray(q, np.uint16), np.asarray(kv, np.uint16)
    H, T, DL = q.shape[0], kv.shape[0], nope_width
    qk = np.zeros((H, T), A.U32)
    for s in range(0, q.shape[1], 16):
        qk = _tile_step(qk, q[:, None, s:s + 16], kv[None, :, s:s + 16])
    qk = A.mul_rn(qk, A.U32(scale))
    e_max, e_sum, acc = np.full(H, F_NINF, A.U32), np.zeros(H, A.U32), np.zeros((H, DL), A.U32)
    for n0 in range(0, T, TRITON_TILE):
        columns = np.arange(n0, n0 + TRITON_TILE)
        valid, at = columns < T, np.minimum(columns, T - 1)
        scores = np.where(valid[None, :], qk[:, at], A.U32(F_NINF))
        values = np.where(valid[:, None], kv[at, :DL], np.uint16(0)).T
        n = scores[:, 0]
        for j in range(1, TRITON_TILE):
            n = A.fmaxf(n, scores[:, j])
        n = A.fmaxf(n, e_max)
        rescale, p = _exp(_sub(e_max, n)), _exp(_sub(scores, n[:, None]))
        acc = A.mul_rn(acc, rescale[:, None])
        pb = A.f2fp_bf16(p).astype(np.uint16)
        for s in range(0, TRITON_TILE, 16):
            acc = _tile_step(acc, pb[:, None, s:s + 16], values[None, :, s:s + 16])
        e_sum, e_max = A.fma_rn(e_sum, rescale, _tile_sum(p)), n
    partial = _div_full(acc, e_sum[:, None])
    log_sum = A.add_rn(e_max, np.array([LW.nv_logf(int(x)) for x in e_sum], A.U32))
    # the combine of the one split, from the empty state: maximum -inf, sum and output +0
    n, zero = A.fmaxf(log_sum, A.U32(F_NINF)), np.zeros(H, A.U32)
    old, weight = _exp(_sub(np.full(H, F_NINF, A.U32), n)), _exp(_sub(log_sum, n))
    out = A.fma_rn(zero[:, None], old[:, None], A.mul_rn(weight[:, None], partial))
    return A.f2fp_bf16(_div_full(out, A.fma_rn(zero, old, weight)[:, None])).astype(np.uint16)


def gather_row(nope, scales, rope, group_size: int) -> list[int]:
    """flashmla_prefill's gather of one cache row: bf16(e4m3) * (the e8m0 byte << 7), then the RoPE elements."""
    return [bmul(cvt(e4m3(int(n))), shl(int(scales[d // group_size]))) for d, n in enumerate(nope)] + [int(r) for r in rope]


def _dot(q, k):
    acc = 0
    for t in range(0, len(q), 16):
        acc = P.HopperBF16WgmmaDot16.evaluate(acc, *q[t:t + 16], *k[t:t + 16])
    return acc


def _lanes(p, tile):
    out = []
    for t in range(4):
        pairs = [add(p[8 * j + 2 * t], p[8 * j + 2 * t + 1]) for j in range(tile // 8)]
        acc = pairs[0]
        for x in pairs[1:]:
            acc = add(acc, x)
        out.append(acc)
    return out


def _pv(acc, pb, rows, cols):
    for k0 in range(0, len(pb), 16):
        acc = [P.HopperBF16WgmmaDot16.evaluate(a, *pb[k0:k0 + 16], *[rows[k0 + j][d] for j in range(16)]) for a, d in zip(acc, cols)]
    return acc


def mla_prefill(q, kv, index, length: int, rows_total: int, sink, scale: int, *, tile: int) -> np.ndarray:
    """flashmla_prefill: q heads x D, kv: the token's N gathered rows, index: N i32; length and rows_total i32; sink: heads f32.
    Returns heads x D bf16 words."""
    N, D = kv.shape
    H = D // 2
    valid = []
    for r in range(N):
        i = np.int32(np.uint32(int(index[r]) & 0xFFFFFFFF))
        valid.append(int(0 <= i < np.int32(np.uint32(rows_total)) and r < np.int32(np.uint32(length))))
    rows = [[int(x) if v else 0 for x in kv[r]] for r, v in enumerate(valid)]
    out = []
    for h in range(len(q)):
        qh = [int(x) for x in q[h]]
        qr = qh[H:] + qh[:H]
        m = F_MAX_INIT
        lanes, lo, hi = None, [0] * H, [0] * (D - H)
        for j in range(N // (2 * tile)):
            r0, r1 = 2 * j * tile, (2 * j + 1) * tile
            s0 = [_dot(qh, rows[r0 + c]) if valid[r0 + c] else F_NINF for c in range(tile)]
            s1 = [_dot(qr, rows[r1 + c][H:] + rows[r1 + c][:H]) if valid[r1 + c] else F_NINF for c in range(tile)]
            cur = []
            for s in (s0, s1):
                mx = F_NINF
                for x in s:
                    mx = fmax(mx, x)
                cur.append(mul(mx, scale))
            m0 = fmax(m, cur[0])
            m1 = fmax(m0, cur[1])
            sf = ex2f(add(m0, neg(m1)))
            p0 = [ex2f(fma(x, scale, neg(m0))) for x in s0]
            p1 = [ex2f(fma(x, scale, neg(m1))) for x in s1]
            u0, u1 = _lanes(p0, tile), _lanes(p1, tile)
            if j == 0:
                l0, l1 = [mul(u, sf) for u in u0], u1
            else:
                so0, so1 = ex2f(add(m, neg(m0))), ex2f(add(m, neg(m1)))
                l0 = [mul(fma(lanes[t], so0, u0[t]), sf) for t in range(4)]
                l1 = [fma(lanes[4 + t], so1, u1[t]) for t in range(4)]
                lo, hi = [mul(x, so0) for x in lo], [mul(x, so1) for x in hi]
            pb0, pb1 = [cvt(x) for x in p0], [cvt(x) for x in p1]
            lo = _pv(lo, pb0, rows[r0:r1], range(H))
            lo = _pv([mul(x, sf) for x in lo], pb1, rows[r1:r1 + tile], range(H))
            hi = _pv(hi, pb1, rows[r1:r1 + tile], range(H, D))
            hi = _pv(hi, [cvt(mul(x, sf)) for x in p0], rows[r0:r1], range(H, D))
            m, lanes = m1, l0 + l1
        total = add(add(add(lanes[0], lanes[1]), add(lanes[2], lanes[3])), add(add(lanes[4], lanes[5]), add(lanes[6], lanes[7])))
        den = add(total, ex2f(add(mul(int(sink[h]), L2E), neg(m))))
        weight = sel(eq(total, 0), 0, div(F_ONE, den))
        out.append([cvt(mul(x, weight)) for x in lo + hi])
    return np.array(out, dtype=np.uint16)
