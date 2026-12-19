"""`cross_entropy_backward`'s functions on bf16 (uint16) and f32 (uint32) words, rows on the first axis."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK
from operations.loss import log_softmax_reference as LS

U32 = np.uint32
NO_POSITION = U32(0xFFFFFFFF)


def targets(target, gradient, width: int) -> np.ndarray:
    """(R, 33): the target's position in each tile (NO_POSITION where it isn't), then +0 + gradient (+0 if invalid)."""
    t, g = np.asarray(target, U32), np.asarray(gradient, U32)
    valid = t < width
    pos = np.full((len(t), LS.LANES), NO_POSITION, U32)
    k, w, c = t >> 12, (t >> 7) & 31, t & 127
    rows = np.nonzero(valid)[0]
    pos[rows, w[rows]] = (128 * k + c)[rows]
    return np.concatenate([pos, np.where(valid, TK.add(U32(0), g), U32(0))[:, None]], 1)


def element_backward(x, hit, mx, ls, s, g) -> np.ndarray:
    go = np.where(np.asarray(hit, bool), np.asarray(g, U32), U32(0))
    return TK.bf16(TK.fma(TK.neg(LS.expf(LS.element(x, mx, ls))), s, go))


def row_backward(x, target, mx, ls, g) -> np.ndarray:
    x, t = np.atleast_2d(np.asarray(x, np.uint16)), np.asarray(target, U32).reshape(-1)
    width = x.shape[1]
    hit = (np.arange(width)[None, :] == t[:, None]) & (t < width)[:, None]
    s = targets(t, g, width)[:, LS.LANES]
    col = lambda a: np.asarray(a, U32)[:, None]  # noqa: E731
    return element_backward(x, hit, col(mx), col(ls), col(s), col(g))
