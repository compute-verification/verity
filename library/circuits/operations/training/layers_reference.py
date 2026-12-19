"""`layers`' reference on bf16 (u16) and f32 (u32) words in numpy, vectorised over rows."""
from __future__ import annotations

from functools import cache

import numpy as np
from verity.circuits.ops import mufu as MU

from op_circuits.numerics import torch_kernels as TK

U32 = np.uint32
ONE, TWO, NEG_ONE, NEG_HALF = U32(0x3F800000), U32(0x40000000), U32(0xBF800000), U32(0xBF000000)
WARP, VECTOR, WARPS = 32, 4, 4


def _f32(x: float) -> np.uint32:
    return np.float32(x).view(U32)


def _rsqrt(v: np.ndarray) -> np.ndarray:
    return MU.rsqrt_approx_words(np.asarray(v, U32), MU.table("rsq")).astype(U32)


# --- layer norm ------------------------------------------------------------------------------------------------------------

def _sub(a, b):
    return TK.fma(b, NEG_ONE, a)


def _combine(b, a, zero):
    (mb, sb, cb), (ma, sa, ca) = b, a
    count = ca + cb
    if count == 0:
        return zero, zero, 0
    coef = np.float32(1.0) / np.float32(count)
    na, nb = (np.float32(ca) * coef).view(U32), (np.float32(cb) * coef).view(U32)
    delta = _sub(mb, ma)
    mean = TK.fma(na, ma, TK.mul(nb, mb))
    sigma2 = TK.fma(TK.mul(TK.mul(delta, delta), _f32(ca)), nb, TK.add(sa, sb))
    return mean, sigma2, count


def layer_norm(x, weight, bias, eps) -> np.ndarray:
    """x (rows, width) bf16 words, weight and bias (width,), eps an f32 word -> (rows, width) bf16 words."""
    x = np.asarray(x, np.uint16)
    R, N = x.shape
    xf, zero = TK.f32(x), np.zeros(R, U32)
    threads = []
    for t in range(WARP * WARPS):
        mean, sigma2, count = zero, zero, 0
        for i in range(t, N // VECTOR, WARP * WARPS):
            for j in range(VECTOR):
                v = xf[:, VECTOR * i + j]
                count += 1
                delta = _sub(v, mean)
                mean = TK.fma(delta, (np.float32(1.0) / np.float32(count)).view(U32), mean)
                sigma2 = TK.fma(delta, _sub(v, mean), sigma2)
        threads.append((mean, sigma2, count))
    warps = []
    for w in range(WARPS):
        lanes = threads[WARP * w:WARP * (w + 1)]
        for offset in (16, 8, 4, 2, 1):
            lanes = [_combine(lanes[i], lanes[i + offset], zero) if i + offset < WARP else lanes[i] for i in range(WARP)]
        warps.append(lanes[0])
    mean, sigma2, _ = _combine(_combine(warps[0], warps[2], zero), _combine(warps[1], warps[3], zero), zero)
    rstd = _rsqrt(TK.add(TK.div(sigma2, _f32(N)), U32(eps)))[:, None]
    return TK.bf16(TK.fma(TK.f32(weight)[None, :], TK.mul(rstd, _sub(xf, mean[:, None])), TK.f32(bias)[None, :]))


# --- RMS norm --------------------------------------------------------------------------------------------------------------

def row_sum(p: np.ndarray, lanes: int) -> np.ndarray:
    """`Reduce.cuh`'s float4 sum of each row of p (rows, width) of f32 words at ``lanes`` threads."""
    R, H = p.shape
    sums = []
    for lane in range(lanes):
        acc = [np.zeros(R, U32) for _ in range(4)]
        for v in range(lane, H // 4, lanes):
            acc = [TK.add(a, p[:, 4 * v + i]) for i, a in enumerate(acc)]
        sums.append(TK.add(TK.add(TK.add(acc[0], acc[1]), acc[2]), acc[3]))
    off = lanes // 2
    while off:
        sums = [TK.add(sums[i], sums[i + off]) for i in range(off)]
        off //= 2
    return sums[0]


def rms_norm_forward(x, weight, eps, lanes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x (rows, width) and weight (width,) bf16 words, eps an f32 word -> (y, normed, rstd)."""
    x32 = TK.f32(x)
    H = x32.shape[1]
    s = row_sum(TK.mul(x32, x32), lanes)
    rstd = _rsqrt(TK.add(TK.mul(s, (np.float32(1) / np.float32(H)).view(U32)), U32(eps)))
    normed = TK.bf16(TK.mul(x32, rstd[:, None]))
    return TK.bf16_mul(np.asarray(weight)[None, :], normed), normed, rstd


def rms_norm_backward(gradient, x, weight, rstd, lanes: int) -> np.ndarray:
    """gradient and x (rows, width), weight (width,) bf16 words, rstd (rows,) f32 words -> x's gradient (rows, width)."""
    x32, r = TK.f32(x), np.asarray(rstd, U32)[:, None]
    g = TK.f32(TK.bf16_mul(gradient, np.asarray(weight)[None, :]))
    gr = row_sum(TK.mul(g, x32), lanes)[:, None]
    gv = TK.mul(TK.mul(gr, NEG_HALF), TK.mul(TK.mul(r, r), r))
    gp = TK.mul(gv, U32(np.float32(1.0 / x32.shape[1]).view(U32)))
    return TK.bf16(TK.add(TK.mul(g, r), TK.mul(gp, TK.mul(x32, TWO))))


def _block_y(ys):
    return TK.add(TK.add(ys[0], ys[2]), TK.add(ys[1], ys[3]))


def rms_norm_weight_gradient(gradient, normed, blocks: int) -> np.ndarray:
    """gradient and normed (columns, rows) bf16 words -> each column's gradient word (columns,)."""
    p = TK.f32(TK.bf16_mul(gradient, normed))
    M, stride, zero = p.shape[1], 4 * blocks, np.zeros(p.shape[0], U32)
    parts = []
    for c in range(blocks):
        ys = []
        for y in range(4):
            idx, acc = y + 4 * c, [zero] * 4
            while idx + 3 * stride < M:
                acc = [TK.add(a, p[:, idx + i * stride]) for i, a in enumerate(acc)]
                idx += 4 * stride
            for i in range(4):
                if idx >= M:
                    break
                acc[i] = TK.add(acc[i], p[:, idx])
                idx += stride
            ys.append(TK.add(TK.add(TK.add(acc[0], acc[1]), acc[2]), acc[3]))
        parts.append(_block_y(ys))
    if blocks == 1:
        return TK.bf16(parts[0])
    ys = []
    for y in range(4):
        v = zero
        for j in range(y, blocks, 4):
            v = TK.add(v, parts[j])
        ys.append(v)
    return TK.bf16(_block_y(ys))


# --- the rotary embedding ----------------------------------------------------------------------------------------------------

def _neg(h):
    return np.asarray(h, np.uint16) ^ np.uint16(0x8000)


def rotary_embedding_forward(x, cos_sin) -> np.ndarray:
    """x (rows, width) and cos_sin (rows, width) bf16 words -> (rows, width)."""
    x, cs = np.asarray(x, np.uint16), np.asarray(cos_sin, np.uint16)
    R = x.shape[-1] // 2
    c, s = np.concatenate([cs[..., :R]] * 2, -1), np.concatenate([cs[..., R:]] * 2, -1)
    r = np.concatenate([_neg(x[..., R:]), x[..., :R]], -1)
    return TK.bf16_add(TK.bf16_mul(x, c), TK.bf16_mul(r, s))


def rotary_embedding_backward(gradient, cos_sin) -> np.ndarray:
    g, cs = np.asarray(gradient, np.uint16), np.asarray(cos_sin, np.uint16)
    R = g.shape[-1] // 2
    c, s = np.concatenate([cs[..., :R]] * 2, -1), np.concatenate([cs[..., R:]] * 2, -1)
    a, b = TK.bf16_mul(g, c), TK.bf16_mul(g, s)
    out = TK.bf16_add(a, np.concatenate([b[..., R:], _neg(b[..., :R])], -1))
    return np.where(out == 0x8000, np.uint16(0), out).astype(np.uint16)


# --- SiLU's gradient ---------------------------------------------------------------------------------------------------------

@cache
def _sigmoid() -> tuple[np.ndarray, np.ndarray]:
    """Per bf16 word x: s = RN(1 / RN(1 + expf(-x))) and RN(1 - s), expf `__nv_expf` on MUFU.EX2 with FTZ."""
    e = TK.expf((np.arange(1 << 16, dtype=U32) << 16) ^ U32(0x80000000))
    s = TK.div(ONE, TK.add(ONE, e))
    return s, TK.add(ONE, TK.neg(s))


def silu_backward(gradient, x, math: str) -> np.ndarray:
    """bf16(RN(RN(gradient s) t)), t = 1 + x RN(1 - s): one FMA under math "fma", else a multiply then an add."""
    s, oms = _sigmoid()
    i = np.asarray(x, np.int64)
    x32 = TK.f32(x)
    t = TK.fma(x32, oms[i], ONE) if math == "fma" else TK.add(ONE, TK.mul(x32, oms[i]))
    return TK.bf16(TK.mul(TK.mul(TK.f32(gradient), s[i]), t))
