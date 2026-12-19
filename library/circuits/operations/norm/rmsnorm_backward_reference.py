"""`rmsnorm_backward`'s reference on bf16 (u16) and f32 (u32) words in numpy, vectorised over rows."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK
from operations.norm.rmsnorm_reference import row_sum

U32 = np.uint32
TWO, NEG_HALF = U32(0x40000000), U32(0xBF000000)


def rms_norm_backward(gradient, x, weight, rstd, block: int) -> np.ndarray:
    """gradient and x (rows, width), weight (width,) bf16 words, rstd (rows,) f32 words -> x's gradient (rows, width)."""
    x32, r = TK.f32(x), np.asarray(rstd, U32)[:, None]
    g = TK.f32(TK.bf16_mul(gradient, np.asarray(weight)[None, :]))
    gr = row_sum(TK.mul(g, x32), block)[:, None]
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
