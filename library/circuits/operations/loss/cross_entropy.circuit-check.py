"""circuit-check's bindings of `operations.loss.cross_entropy`, at the least width the block kernel runs at (three loads a thread)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import cross_entropy as L

    return [bind(L.CrossEntropyRow, width=12288)]
