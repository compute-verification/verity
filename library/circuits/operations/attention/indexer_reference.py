"""`indexer`'s reference on words: each Definition's arithmetic written out step by step over the word primitives' own
functions, a row of words (uint arrays) in, words out."""
from __future__ import annotations

import numpy as np

from verity.circuits.ops import fp32 as W
from verity.circuits.ops import mufu as M
from verity.circuits.ops import prims as P
from verity.circuits.ops import scalar as SC

M32 = 0xFFFFFFFF
WARP = 32
#: `__nv_log2f`'s exponent offset and mask, its polynomial in Horner order, log2(e); 2^-23, -1, 1e-4, 448
LOG2F_OFFSET, LOG2F_MASK = (-0x3F3504F3) & M32, 0xFF800000
LOG2F_POLY = (0x3DC6B27F, 0xBE2C7F30, 0x3E2FCF2A, 0xBE374E43, 0x3E520BF4, 0xBE763C8B, 0x3E93BF99, 0xBEB8AA49, 0x3EF6384A,
              0xBF38AA3B)
LOG2F_LOG2E, F_2M23, F_NEG1, F_1EM4, F_448 = 0x3FB8AA3B, 0x34000000, 0xBF800000, 0x38D1B717, 0x43E00000
F_INV448, F_FLT_MIN, F_HALF = 0x3B124925, 0x00800000, 0x3F000000

cvt, f2fp, e4m3 = P.Bf16ToF32.evaluate, P.F2fpBf16.evaluate, P.F32ToE4m3Sat.evaluate
add, mul, fma, div = W.F32Add.evaluate, W.F32Mul.evaluate, W.F32Fma.evaluate, W.F32Div.evaluate
fma_ftz, ex2, rcp, scale_a, rsqrt = W.F32FmaFtz.evaluate, M.MufuEx2Ftz.evaluate, M.DivFullRcp.evaluate, M.DivFullScaleA.evaluate, \
    M.RsqrtApprox.evaluate
fabs, fmaxf, neg, iadd = SC.F32Fabs.evaluate, SC.F32Fmaxf.evaluate, SC.F32Neg.evaluate, SC.I32Add.evaluate


def bits(v: float) -> int:
    return int(np.float32(v).view(np.uint32))


def i2f(a: int) -> int:
    """`cvt.rn.f32.s32`."""
    return bits(float(np.float32(a - (1 << 32) if a >> 31 else a)))


def ceil_ftz(x: int) -> int:
    """`cvt.rpi.ftz.f32.f32`: a subnormal flushed to the zero of its sign, then rounded toward +inf; NaN 0x7FFFFFFF."""
    e = (x >> 23) & 0xFF
    if e == 0xFF:
        return 0x7FFFFFFF if x & 0x7FFFFF else x
    if e == 0:
        return x & 0x80000000
    if e >= 150:
        return x
    if e < 127:
        return 0x80000000 if x >> 31 else 0x3F800000
    mask = (1 << (150 - e)) - 1
    if not x & mask:
        return x
    return x & ~mask & M32 if x >> 31 else ((x | mask) + 1) & M32


def tree(vals: list, op):
    while len(vals) > 1:
        h = len(vals) // 2
        vals = [op(vals[t], vals[t + h]) for t in range(h)]
    return vals[0]


def ue8m0(x: list[int]) -> tuple[list[int], int]:
    """The Triton kernels' ue8m0 quantisation: scale = ex2(ceil(log2f(max(amax, 1e-4) / 448))), q = e4m3(x / scale)."""
    s = div(fmaxf(tree([fabs(v) for v in x], fmaxf), F_1EM4), F_448)
    e = ((s + LOG2F_OFFSET) & M32) & LOG2F_MASK
    t = add((s - e) & M32, F_NEG1)
    ef = fma_ftz(i2f(e), F_2M23, 0)
    p = fma_ftz(LOG2F_POLY[0], t, LOG2F_POLY[1])
    for c in LOG2F_POLY[2:]:
        p = fma_ftz(p, t, c)
    scale = ex2(ceil_ftz(add(ef, fma_ftz(t, LOG2F_LOG2E, mul(t, mul(t, p))))))
    return [e4m3(div(v, scale)) for v in x], scale


def rotate(x: list[int], rotary: list[int], R: int) -> list[int]:
    half, out = R // 2, list(x)
    for i in range(R):
        partner = neg(x[i ^ 1]) if i % 2 == 0 else x[i ^ 1]
        out[i] = fma(x[i], cvt(rotary[i // 2]), mul(partner, cvt(rotary[half + i // 2])))
    return out


def indexer_key(key, weight, bias, rotary, eps: float) -> tuple[list[int], int]:
    """`IndexerKey_v1`: the LayerNorm, the rotation and the ue8m0 quantisation of one key slot."""
    D, R = len(key), len(rotary)
    x = [cvt(int(v)) for v in key]
    n = bits(D)
    warps = range(D // WARP)
    mean = mul(scale_a(tree([tree(x[WARP * g:WARP * g + WARP], add) for g in warps], add), n), rcp(n))
    d = [add(v, neg(mean)) for v in x]
    sq = [tree([fma(d[WARP * g + t], d[WARP * g + t], mul(d[WARP * g + t + 16], d[WARP * g + t + 16])) for t in range(16)], add)
          for g in warps]
    rstd = rsqrt(add(bits(eps), mul(scale_a(tree(sq, add), n), rcp(n))))
    normed = [fma(mul(d[i], rstd), int(weight[i]), int(bias[i])) for i in range(D)]
    return ue8m0(rotate(normed, [int(c) for c in rotary], R))


def indexer_query_head(query, rotary, weight: int, heads: int, routine: str) -> tuple[list[int], int]:
    """`IndexerQueryHead_v1`: one head's rotation, quantisation and weight."""
    D = len(query)
    x = rotate([cvt(int(v)) for v in query], [int(c) for c in rotary], len(rotary))
    if routine == "triton":
        q, scale = ue8m0(x)
        return q, mul(bits(heads ** -0.5), mul(bits(D ** -0.5), mul(scale, cvt(int(weight)))))
    amax = fmaxf(F_1EM4, tree([fabs(v) for v in x], fmaxf))
    e = (iadd(mul(amax, F_INV448), 0x007FFFFF)) & 0x7F800000
    inv = (0x7F000000 - e) & M32
    return [e4m3(mul(v, inv)) for v in x], mul(mul(cvt(int(weight)), e), bits(D ** -0.5 * heads ** -0.5))


def indexer_logit(query, weights, key, scale: int, routine: str) -> int:
    """`IndexerLogitsElement_v1`: one query token's logit at one key."""
    H, D = len(query), len(key)
    dot = (P.BlackwellE4m3QmmaDot32 if routine == "deepgemm_tcgen05" else P.HopperE4m3QgmmaDot32).evaluate
    key = [int(v) for v in key]
    acc = []
    for h in range(H):
        a = 0
        for s in range(D // 32):
            a = dot(a, *key[32 * s:32 * s + 32], *[int(v) for v in query[h][32 * s:32 * s + 32]])
        acc.append(add(a, fabs(a)) if routine == "deepgemm_tcgen05" else fmaxf(a, 0))
    w = [int(v) for v in weights]
    if routine == "deepgemm_tcgen05":
        lanes = []
        for lane in range(4):
            s = 0
            for h in range(lane, H, 4):
                s = fma(acc[h], w[h], s)
            lanes.append(s)
        return mul(mul(add(add(lanes[0], lanes[2]), add(lanes[1], lanes[3])), F_HALF), scale)
    v = []
    for c in range(4):
        sums = []
        for pair in (0, 1):
            hs = [2 * c + pair + 8 * j for j in range(H // 8)]
            s = fma(acc[hs[0]], w[hs[0]], mul(acc[hs[1]], w[hs[1]])) if len(hs) > 1 else mul(acc[hs[0]], w[hs[0]])
            for h in hs[2 if len(hs) > 1 else 1:]:
                s = fma(acc[h], w[h], s)
            sums.append(s)
        v.append(mul(add(sums[0], sums[1]), scale))
    return add(add(v[0], v[1]), add(v[2], v[3]))


def rms_scale(x: list[int], eps: float) -> int:
    """r = rsqrt(eps + div.full(sum of squares, N)), the sum each of 128 threads' FMA chain over its registers, the warps'
    butterflies and their tree."""
    N, threads = len(x), 128
    E = N // threads
    V = min(E, 8)
    lanes = []
    for t in range(threads):
        v = [x[(k // V) * threads * V + V * t + k % V] for k in range(E)]
        s = fma(v[0], v[0], mul(v[1], v[1]))
        for e in v[2:]:
            s = fma(e, e, s)
        lanes.append(s)
    n = bits(N)
    total = tree([tree(lanes[WARP * g:WARP * g + WARP], add) for g in range(threads // WARP)], add)
    return rsqrt(add(bits(eps), mul(scale_a(total, n), rcp(n))))


def latent_cache_row(kv, weight, rotary, eps: float, fmt: str, tile: int | None = None, scale: int | None = None):
    """`LatentCacheRow_v1`: [bf16(y) | k_pe], y = (r * x) * w the normed row, k_pe its rope; and the cache bytes of ``fmt``."""
    R = len(rotary)
    K = len(kv) - R
    x = [cvt(int(v)) for v in kv[:K]]
    r = rms_scale(x, eps)
    y = [mul(mul(r, x[i]), cvt(int(weight[i]))) for i in range(K)]
    rot = []
    for i in range(R // 2):
        x0, x1 = cvt(int(kv[K + 2 * i])), cvt(int(kv[K + 2 * i + 1]))
        c, s = cvt(int(rotary[i])), cvt(int(rotary[R // 2 + i]))
        rot += [fma(x0, c, neg(mul(x1, s))), fma(x0, s, mul(x1, c))]
    row = [f2fp(v) for v in y] + [W.f32_to_bf16_rn_bits(v, W.BF16_NAN_TORCH) for v in rot]
    if fmt == "bf16":
        return row
    if fmt == "e4m3":
        inv = rcp(scale)
        return row, [e4m3(mul(scale_a(v, scale), inv)) for v in y + rot]
    q, scales = [], []
    for j in range(K // tile):
        part = y[j * tile:(j + 1) * tile]
        E = tile // WARP
        lanes = []
        for t in range(WARP):
            a = fabs(part[E * t])
            for v in part[E * t + 1:E * t + E]:
                a = fmaxf(a, fabs(v))
            lanes.append(a)
        amax = tree(lanes, fmaxf)
        s = fmaxf(mul(amax, F_INV448), F_FLT_MIN)
        inv = rcp(s)
        q += [e4m3(mul(scale_a(v, s), inv)) for v in part]
        scales.append(s)
    return row, q, scales


def attention_query_head(nope, rope, rotary, scale: float) -> list[int]:
    """`LatentAttentionQueryHead_v1`: [e4m3(f32(nope_i) / query_scale) | e4m3(r_j / query_scale)], the division by its reciprocal."""
    inv = div(bits(1.0), bits(scale))
    rot = rotate([cvt(int(v)) for v in rope], [int(c) for c in rotary], len(rotary))
    return [e4m3(mul(v, inv)) for v in [cvt(int(v)) for v in nope] + rot]

