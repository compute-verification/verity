"""`combine.ExpertCombine` and `combine.SharedExpertCombine`'s reference in numpy, on bf16 words."""
from __future__ import annotations

import numpy as np

from op_circuits.numerics import derived_rows as DR


def _add(a, b) -> np.ndarray:
    with np.errstate(all="ignore"):
        return DR.add_rn(a, b)


def expert_combine(parts: np.ndarray, weights: np.ndarray | None = None, *, ROUTINE: str) -> np.ndarray:
    """``ExpertCombine_v1`` on [.., TOPK, H] bf16 parts (and [.., TOPK] bf16 weights under "fma"): [.., H] bf16 words."""
    y = DR.bf16_to_f32_words(parts)
    acc = np.zeros(y.shape[:-2] + y.shape[-1:], dtype=np.uint32)
    if ROUTINE == "add":
        for k in range(y.shape[-2]):
            acc = _add(acc, y[..., k, :])
    elif ROUTINE == "fma":
        w = DR.bf16_to_f32_words(weights)
        with np.errstate(all="ignore"):
            for k in range(y.shape[-2]):
                acc = DR.fma_ftz(np.broadcast_to(w[..., k, None], acc.shape), y[..., k, :], acc)
    else:
        raise ValueError(f"expert_combine: no routine {ROUTINE!r}")
    return DR.f2fp_bf16(acc)


def shared_expert_combine(routed: np.ndarray, shared: np.ndarray, *, SCALE: float) -> np.ndarray:
    """``SharedExpertCombine_v1`` on bf16 words of one shape."""
    s = np.full(np.shape(routed), np.float32(SCALE).view(np.uint32), dtype=np.uint32)
    with np.errstate(all="ignore"):
        scaled = DR.f2fp_bf16(DR.mul_rn(DR.bf16_to_f32_words(routed), s))
        return DR.f2fp_bf16(DR.add_rn(DR.bf16_to_f32_words(shared), DR.bf16_to_f32_words(scaled)))
