"""`cross_entropy`'s functions on bf16 (uint16) and f32 (uint32) words, rows on the first axis."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK
from operations.loss import log_softmax_reference as LS

U32 = np.uint32


def row_end(tile_maxes, tile_sums, x_target) -> np.ndarray:
    """(R, 3): max, logsum, the target's log-probability."""
    mx, ls = TK.warp_reduce(tile_maxes, TK.max_combine), LS.logf(TK.warp_reduce(tile_sums, TK.add))
    return np.stack([mx, ls, LS.element(x_target, mx, ls)], 1)


def row(x, target) -> np.ndarray:
    x, t = np.atleast_2d(np.asarray(x, np.uint16)), np.asarray(target, U32).reshape(-1)
    width = x.shape[1]
    ts = LS.tiles(x)
    m = np.stack([LS.tile_max(ts[:, w]) for w in range(LS.LANES)], 1)
    s = np.stack([LS.tile_sum_exp(ts[:, w], m) for w in range(LS.LANES)], 1)
    xt = np.where(t < width, x[np.arange(len(x)), np.minimum(t, width - 1)], 0x7FFF)
    return row_end(m, s, xt)
