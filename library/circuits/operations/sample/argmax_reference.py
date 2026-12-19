"""`argmax.ArgmaxIndex`'s reference in numpy, on rows of bf16 (uint16) or f32 (uint32) words."""
from __future__ import annotations

import numpy as np


def values(words: np.ndarray, fmt: str) -> np.ndarray:
    """The words' values as float32, bf16 widened exactly."""
    w = np.asarray(words)
    if fmt == "bf16":
        return (w.astype(np.uint32) << 16).view(np.float32)
    return w.astype(np.uint32).view(np.float32)


def argmax(logits: np.ndarray, fmt: str, nan: str) -> np.ndarray:
    """`ArgmaxIndex_v1{format=fmt, nan=nan}` on each row (the last axis) of ``logits``: the first index of the maximum, +0 = -0;
    "skipped": index 0 when logits[0] is a NaN, no other NaN taken; "selected": the first NaN when the row holds one."""
    f = values(logits, fmt)
    isnan = np.isnan(f)
    best = np.argmax(np.where(isnan, -np.inf, f), axis=-1)
    if nan == "selected":
        return np.where(isnan.any(axis=-1), np.argmax(isnan, axis=-1), best).astype(np.int32)
    return np.where(isnan[..., 0], 0, best).astype(np.int32)
