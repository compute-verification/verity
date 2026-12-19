"""`gated_backward.GatedActivationBackward`'s reference on bf16 words in numpy."""
from __future__ import annotations

from functools import cache

import numpy as np

from op_circuits.numerics import torch_kernels as TK

U32 = np.uint32
ONE = U32(0x3F800000)


@cache
def _sigmoid() -> tuple[np.ndarray, np.ndarray]:
    """Per bf16 gate word: s = RN(1 / RN(1 + expf(-gate))) and RN(1 - s), expf `__nv_expf` on MUFU.EX2 with FTZ."""
    e = TK.expf((np.arange(1 << 16, dtype=U32) << 16) ^ U32(0x80000000))
    s = TK.div(ONE, TK.add(ONE, e))
    return s, TK.add(ONE, TK.neg(s))


def silu_backward(gradient, gate, contraction: str) -> np.ndarray:
    """bf16(RN(RN(gradient s) t)), t = 1 + gate RN(1 - s): one FMA under contraction "fma", else a multiply then an add."""
    s, oms = _sigmoid()
    i = np.asarray(gate, np.int64)
    g32 = TK.f32(gate)
    t = TK.fma(g32, oms[i], ONE) if contraction == "fma" else TK.add(ONE, TK.mul(g32, oms[i]))
    return TK.bf16(TK.mul(TK.mul(TK.f32(gradient), s[i]), t)).astype(np.uint16)
