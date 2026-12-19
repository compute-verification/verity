"""`layer.LayerNorm`'s reference on bf16 (u16) and f32 (u32) words in numpy, vectorised over rows."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import mufu as MU

from op_circuits.numerics import torch_kernels as TK

U32 = np.uint32
NEG_ONE = U32(0xBF800000)
WARP, VECTOR, WARPS = 32, 4, 4


def _f32(x: float) -> np.uint32:
    return np.float32(x).view(U32)


def _rsqrt(v: np.ndarray) -> np.ndarray:
    return MU.rsqrt_approx_words(np.asarray(v, U32), MU.table("rsq")).astype(U32)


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
