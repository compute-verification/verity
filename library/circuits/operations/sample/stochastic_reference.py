"""`stochastic`'s functions on f32 words (numpy uint32)."""
from __future__ import annotations

import numpy as np

from operations.sample import random_reference as R

U32 = np.uint32
LOWEST = 0xFF7FFFFF
THREADS, VECTOR = 1024, 4


def gumbel(logits, seed: int, position: int, temperature: int) -> int:
    """The first index of the maximum of ``logits[v] + g[v]`` (add.ftz), or of the logits at temperature +-0, by the strict
    ``>``: a NaN never wins, and lane 0 is kept while it is one."""
    from op_circuits.registry.sampling import add_ftz

    key = R.stream_key(seed, position)
    noisy = temperature & 0x7FFFFFFF != 0
    y = [add_ftz(int(x), R.lane(key, v)) if noisy else int(x) for v, x in enumerate(np.asarray(logits, U32))]
    f = np.asarray(y, U32).view(np.float32)
    best = 0
    for v in range(1, len(f)):
        if f[v] > f[best]:
            best = v
    return best


def _order(width: int) -> np.ndarray:
    """Each thread's elements in the order it folds them, -1 where it has none."""
    t = np.arange(THREADS)
    last = width % (VECTOR * THREADS)
    cols = [t * VECTOR + k * VECTOR * THREADS + j for k in range((width - last) // (VECTOR * THREADS)) for j in range(VECTOR)]
    for m in range(-(-last // THREADS)):
        o = width - last + t + m * THREADS
        cols.append(np.where(o < width, o, -1))
    return np.stack(cols, 1)


def softmax(x) -> np.ndarray:
    """``torch.softmax(x, -1, dtype=float32)`` on f32 rows (R, width) by ``cunn_SoftMaxForward<4>``."""
    from op_circuits.numerics import torch_kernels as TK
    from op_circuits.numerics.derived_rows import fma_rn, mufu_ex2_ftz

    def expf(v):
        t = TK.as_f32(fma_rn(v, U32(0x3BBB989D), U32(0x3F000000))).astype(np.float64)
        s = np.where(np.isnan(t) | (t <= 0), 0.0, np.minimum(t, 1.0))
        L = 1 + np.floor(s * 252.0).astype(np.int64)
        f = fma_rn(v, U32(0x3FB8AA3B), TK.as_u32((127 - L).astype(np.float32)))
        return TK.mul(mufu_ex2_ftz(fma_rn(v, U32(0x32A57060), f)), (L << 23).astype(U32))

    def block(v, op):
        return TK.warp_reduce(TK.warp_reduce(v.reshape(v.shape[0], THREADS // 32, 32), op), op)

    x = np.atleast_2d(np.asarray(x, U32))
    order = _order(x.shape[1])
    valid, idx = order >= 0, np.where(order >= 0, order, 0)
    m = np.full((x.shape[0], THREADS), LOWEST, U32)
    for c in range(order.shape[1]):
        m = np.where(valid[:, c], TK.fmaxf(m, x[:, idx[:, c]]), m)
    mx = block(m, TK.max_combine)
    e = expf(TK.add(x, TK.neg(mx)[:, None]))
    s = np.zeros((x.shape[0], THREADS), U32)
    for c in range(order.shape[1]):
        s = np.where(valid[:, c], TK.add(s, e[:, idx[:, c]]), s)
    return TK.div(e, block(s, TK.add)[:, None])


def exponential(logits, noise) -> int:
    """``softmax(logits).div_(noise).argmax()``: the first NaN, else the first maximum (+0 and -0 equal)."""
    from op_circuits.numerics import torch_kernels as TK

    q = TK.as_f32(TK.div(softmax(logits)[0], np.asarray(noise, U32)))
    nan = np.isnan(q)
    return int(nan.argmax()) if nan.any() else int(np.argmax(q))
