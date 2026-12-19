"""circuit-check's bindings of `operations.embedding`: the whole table traced whole (V = 64), as a tree of gathers (V = 1100),
and a rank's slice."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import embedding as E

    return [
        bind(E.Embedding, V=64, H=16, START=None),
        bind(E.Embedding, V=1100, H=2, START=None),
        bind(E.Embedding, V=16, H=2, START=16),
    ]
