"""circuit-check's bindings of `operations.pointwise`, one for each operand kind of each operation and format it replaces."""
from __future__ import annotations

from typing import Any

#: (width, operation, format, operand, output)
BINDINGS = [
    (4, "add", "bf16", "vector", "bf16"),
    (8, "add", "bf16", "vector", "f32"),
    (8, "add", "f32", ("constant", 1e-06), "f32"),
    (8, "add", "bf16", ("constant", 1.0), "f32"),
    (8, "add", "f32", "f32_scalar", "f32"),
    (8, "add", "bf16", "f32_scalar", "f32"),
    (8, "square", "bf16", None, "f32"),
    (8, "square", "f32", None, "f32"),
    (8, "multiply", "f32", "vector", "f32"),
    (8, "multiply", "bf16", "f32_scalar", "f32"),
    (8, "multiply", "f32", "f32_scalar", "f32"),
    (8, "multiply", "bf16", "f32_scalar", "bf16"),
    (8, "multiply", "bf16", "bf16_scalar", "bf16"),
    (8, "multiply", "bf16", ("constant", 30.0), "bf16"),
    (8, "divide", "bf16", ("constant", 30.0), "bf16"),
    (8, "divide", "bf16", "f32_scalar", "bf16"),
]


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import pointwise as P

    return [bind(P.Pointwise, width=w, operation=o, format=f, operand=a, output=r) for w, o, f, a, r in BINDINGS]
