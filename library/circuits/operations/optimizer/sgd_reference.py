"""`sgd`'s reference in numpy on words (f32 uint32, f64 uint64): every NaN result 0x7FFFFFFF, the host's scalar CPython's."""
from __future__ import annotations

import numpy as np

from operations.optimizer.adamw_reference import U32, to_f32, f64_value, add, fma, mul


def sgd_step(contraction: str, parameter, gradient, alpha):
    p, g, a = np.broadcast_arrays(*(np.asarray(x, U32) for x in (parameter, gradient, alpha)))
    return fma(a, g, p) if contraction == "fma" else add(p, mul(a, g))


def sgd_step_scalar(learning_rate: int):
    """`SgdStepScalar_v1`: (f32(-lr), ok)."""
    lr = f64_value(learning_rate)
    w, refused = to_f32(-lr)
    return w, not lr < 0.0 and not refused
