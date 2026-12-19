"""A tile's transpose: wiring with no gate.

    TransposeTile_v1{rows, width}   (x: rows x width 16-bit words) -> width x rows     out[c][r] = x[r][c]
"""
from __future__ import annotations

from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.types import Array

from operations.math.bits import BF16

__all__ = ["TransposeTile"]


def _count(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} is a count, at least 1, not {v!r}")
    return v


def _signature(S):
    rows, width = _count("rows", S.rows), _count("width", S.width)
    return (("x", Array(rows, Array(width, BF16))),), Array(width, Array(rows, BF16))


TransposeTile = specialized(
    "TransposeTile", 1, ("rows", "width"),
    lambda S: lambda C, *e: [e[r * S.width + c] for c in range(S.width) for r in range(S.rows)], _signature,
    doc="out[c][r] = x[r][c] for a rows x width tile of 16-bit words")
