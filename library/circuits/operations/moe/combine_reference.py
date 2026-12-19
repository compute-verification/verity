"""`combine.ExpertCombine` and `combine.SharedExpertCombine`'s reference in numpy, on bf16 words."""
from __future__ import annotations

import numpy as np

from operations.math import arrays as A


def expert_combine(parts: np.ndarray, weight: np.ndarray | None = None, *, routine: str) -> np.ndarray:
    """``ExpertCombine_v1`` on [.., k, width] bf16 parts (and [.., k] bf16 weights under "trtllm"): [.., width] bf16 words."""
    y = A.bf16_to_f32_words(parts)
    acc = np.zeros(y.shape[:-2] + y.shape[-1:], dtype=np.uint32)
    with np.errstate(all="ignore"):
        if routine == "vllm":
            for j in range(y.shape[-2]):
                acc = A.add_rn(acc, y[..., j, :])
        elif routine == "trtllm":
            w = A.bf16_to_f32_words(weight)
            for j in range(y.shape[-2]):
                acc = A.fma_ftz(np.broadcast_to(w[..., j, None], acc.shape), y[..., j, :], acc)
        else:
            raise ValueError(f"expert_combine: no routine {routine!r}")
    return A.f2fp_bf16(acc)


def shared_expert_combine(routed: np.ndarray, shared: np.ndarray, *, scale: float) -> np.ndarray:
    """``SharedExpertCombine_v1`` on bf16 words of one shape."""
    s = np.full(np.shape(routed), np.float32(scale).view(np.uint32), dtype=np.uint32)
    with np.errstate(all="ignore"):
        scaled = A.f2fp_bf16(A.mul_rn(A.bf16_to_f32_words(routed), s))
        return A.f2fp_bf16(A.add_rn(A.bf16_to_f32_words(shared), A.bf16_to_f32_words(scaled)))
