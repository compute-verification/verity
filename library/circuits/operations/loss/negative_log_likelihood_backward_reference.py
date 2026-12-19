"""`negative_log_likelihood_backward`'s function on f32 (uint32) words."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import torch_kernels as TK


def nll_loss_backward(gradient, total_weight, aggregation: str) -> np.ndarray:
    g = np.asarray(gradient, np.uint32)
    return TK.neg(TK.div(g, np.asarray(total_weight, np.uint32)) if aggregation == "mean" else g)
