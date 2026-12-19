"""`pointwise.Pointwise`'s reference in numpy float32: words in (uint16 bf16, uint32 f32), words out; a NaN operand's result is the
second operand quieted when it is a NaN, else the first, as x86-64 computes it."""
from __future__ import annotations

import numpy as np

from operations.pointwise import BF16_NAN, constant_bits


def _f32(words: np.ndarray) -> np.ndarray:
    w = np.asarray(words)
    if w.dtype == np.uint16:
        return (w.astype(np.uint32) << 16).view(np.float32)
    return w.astype(np.uint32).view(np.float32)


def _bf16_rn(x: np.ndarray, nan: int) -> np.ndarray:
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return np.where(np.isnan(x), np.uint16(nan), r)


def pointwise(operation: str, operand, output: str, input: np.ndarray, other: np.ndarray | int | None = None) -> np.ndarray:
    """``Pointwise_v1{operation, operand, output}`` on ``input``'s words (its dtype is its format) and ``other``: a vector's or
    a scalar's words, None for a square or a constant."""
    x = _f32(input)
    if operand is None:
        y = x
    elif isinstance(operand, tuple):
        y = np.uint32(constant_bits(operation, operand[1])).view(np.float32)
    else:
        y = _f32(other)
    x, y = np.broadcast_arrays(np.asarray(x, np.float32), np.asarray(y, np.float32))
    with np.errstate(all="ignore"):
        z = np.asarray(x + y if operation == "add" else x * y, dtype=np.float32)
    quiet = lambda v: (v.view(np.uint32) | np.uint32(0x400000)).view(np.float32)  # noqa: E731
    z = np.where(np.isnan(y), quiet(y), np.where(np.isnan(x), quiet(x), z))
    return z.view(np.uint32) if output == "f32" else _bf16_rn(z, BF16_NAN[operation])
