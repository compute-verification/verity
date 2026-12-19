"""`gated_backward.GatedActivationBackward`'s reference on bf16 words in numpy."""
from __future__ import annotations

from functools import cache

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.math import arrays as A
from operations.math import libdevice

U32 = np.uint32
ONE = U32(0x3F800000)


@cache
def _sigmoid() -> tuple[np.ndarray, np.ndarray]:
    """Per bf16 gate word: s = RN(1 / RN(1 + expf(-gate))) and RN(1 - s), expf `__nv_expf` on MUFU.EX2 with FTZ."""
    x = (np.arange(1 << 16, dtype=U32) << 16) ^ U32(0x80000000)
    e = A.canon(np.asarray(evaluate_words(bind(libdevice.ExpF32, routine="cuda_expf"), x), U32).reshape(x.shape))
    s = A.div(ONE, A.add(ONE, e))
    return s, A.add(ONE, A.neg(s))


def silu_backward(gradient, gate, contraction: str) -> np.ndarray:
    """bf16(RN(RN(gradient s) t)), t = 1 + gate RN(1 - s): one FMA under contraction "fma", else a multiply then an add."""
    s, oms = _sigmoid()
    i = np.asarray(gate, np.int64)
    g32 = A.f32(gate)
    t = A.fma(g32, oms[i], ONE) if contraction == "fma" else A.add(ONE, A.mul(g32, oms[i]))
    return A.bf16(A.mul(A.mul(A.f32(gradient), s[i]), t)).astype(np.uint16)
