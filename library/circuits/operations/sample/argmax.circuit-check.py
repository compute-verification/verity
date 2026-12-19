"""circuit-check's bindings of `operations.sample.argmax`, at the smallest statics that reach each shape of the tree and the scan."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """The tree at one, two and three levels (a full group, a remainder, the first group, the root group) in each format and
    NaN rule, and the scan in each format."""
    from verity.circuits.defs import bind

    from operations.sample import argmax as A

    return [
        *(bind(A.ArgmaxIndex, width=v, format="bf16", nan="skipped", reduction="tree") for v in (50, 200, 4161)),
        *(bind(A.ArgmaxIndex, width=v, format="f32", nan="skipped", reduction="tree") for v in (2, 200)),
        *(bind(A.ArgmaxIndex, width=v, format=f, nan="selected", reduction="tree") for f in ("bf16", "f32") for v in (1, 64, 130)),
        *(bind(A.ArgmaxIndex, width=16, format=f, nan="skipped", reduction="scan") for f in ("bf16", "f32")),
        bind(A.ArgmaxIndexStep),
    ]
