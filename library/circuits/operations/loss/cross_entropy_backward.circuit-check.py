"""circuit-check's bindings of `operations.loss.cross_entropy_backward`, at the least width the block kernel runs at (three loads a thread)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import cross_entropy_backward as L

    return [bind(L.CrossEntropyBackwardTargets, width=12288), bind(L.CrossEntropyBackwardTile, width=12288),
            bind(L.CrossEntropyBackwardRow, width=12288)]
