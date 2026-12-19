"""circuit-check's bindings of `operations.norm.layer`, at the smallest width a vector fills."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.norm import layer as L

    return [bind(L.LayerNorm, width=4)]
