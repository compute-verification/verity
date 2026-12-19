"""`softmax`'s reference on f32 words (numpy uint32): the warp kernel word by word, the block kernel on rows."""
from __future__ import annotations

import numpy as np
from verity.circuits.ops import fp32 as W
from verity.circuits.ops import scalar as SC

from operations.math.libdevice_reference import ROUTINES

add, div = W.F32AddV2.evaluate, W.F32DivV2.evaluate
neg = SC.F32Neg.evaluate
NEG_INF, QNAN = 0xFF800000, 0x7FC00000
U32 = np.uint32
LOWEST = 0xFF7FFFFF
THREADS, VECTOR = 1024, 4


def _exp(xs):
    from types import SimpleNamespace

    return [int(x) for x in ROUTINES["ExpF32"](SimpleNamespace(routine="cuda_expf"), np.asarray(xs, dtype=np.uint64))]


def _f(u: int) -> np.float32:
    return np.array([u], np.uint32).view(np.float32)[0]


def _gt(a: int, b: int) -> bool:
    return bool(_f(a) > _f(b))


def warp_lanes(xs, pad):
    p = 1 << (len(xs) - 1).bit_length()
    ws = min(p, 32)
    return [[xs[l + i * ws] if l + i * ws < len(xs) else pad for i in range(p // ws)] for l in range(ws)]


def lane_sums(lanes):
    s = []
    for e in lanes:
        acc = 0
        for x in e:
            acc = add(acc, x)
        s.append(acc)
    while len(s) > 1:
        h = len(s) // 2
        s = [add(s[l], s[l + h]) for l in range(h)]
    return s[0]


def softmax_warp(xs):
    """torch's softmax_warp_forward on an f32 row."""
    el = warp_lanes(list(xs), NEG_INF)
    m = []
    for e in el:
        x = e[0]
        for y in e[1:]:
            x = x if _gt(x, y) else y
        m.append(x)
    off = len(m) // 2
    while off:
        m = [m[l ^ off] if _gt(m[l ^ off], m[l]) else m[l] for l in range(len(m))]
        off //= 2
    ex = [_exp([add(x, neg(m[l])) for x in e]) for l, e in enumerate(el)]
    total = lane_sums(ex)
    ws = len(el)
    return [QNAN if total & 0x7FFFFFFF == 0 else div(ex[j % ws][j // ws], total) for j in range(len(xs))]


def _order(width: int) -> np.ndarray:
    """Each thread's elements in the order it folds them, -1 where it has none."""
    t = np.arange(THREADS)
    last = width % (VECTOR * THREADS)
    cols = [t * VECTOR + k * VECTOR * THREADS + j for k in range((width - last) // (VECTOR * THREADS)) for j in range(VECTOR)]
    for m in range(-(-last // THREADS)):
        o = width - last + t + m * THREADS
        cols.append(np.where(o < width, o, -1))
    return np.stack(cols, 1)


def softmax_block(x) -> np.ndarray:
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


def softmax(x) -> np.ndarray:
    """``torch.softmax(x, -1, dtype=float32)`` on f32 rows (R, width) by the kernel `Softmax_v1` runs at that width."""
    x = np.atleast_2d(np.asarray(x, U32))
    if x.shape[1] <= 2048:
        return np.asarray([softmax_warp(r.tolist()) for r in x], U32)
    return softmax_block(x)
