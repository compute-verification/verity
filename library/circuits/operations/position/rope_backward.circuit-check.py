"""circuit-check's bindings of `operations.position.rope_backward`."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.position import rope_backward as R

    return [bind(R.RotaryEmbeddingBackward, heads=2, width=8), bind(R.RotaryEmbeddingHeadBackward, width=8),
            bind(R.RotaryEmbeddingHeadBackward, width=16)]
