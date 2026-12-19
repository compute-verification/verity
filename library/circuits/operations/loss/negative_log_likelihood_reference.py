"""`negative_log_likelihood`'s function on f32 (uint32) words, one set of rows per row of its operands."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK

U32 = np.uint32


def nll_loss(log_probability, target, width: int, aggregation: str) -> np.ndarray:
    """(R, 2): the loss and total_weight of each set of rows (R, rows)."""
    from operations.loss.negative_log_likelihood import nll_threads

    lp, t = np.atleast_2d(np.asarray(log_probability, U32)), np.atleast_2d(np.asarray(target, U32))
    R, rows = lp.shape
    T = nll_threads(rows)
    sh = np.zeros((R, T), U32)
    for i in range(rows):
        sh[:, i % T] = np.where(t[:, i] < width, TK.add(sh[:, i % T], TK.neg(lp[:, i])), sh[:, i % T])
    stride = T // 2
    while stride:
        sh[:, :stride] = TK.add(sh[:, :stride], sh[:, stride:2 * stride])
        stride //= 2
    tw = np.asarray((t < width).sum(1), np.float32).view(U32)
    return np.stack([TK.div(sh[:, 0], tw) if aggregation == "mean" else sh[:, 0], tw], 1)
