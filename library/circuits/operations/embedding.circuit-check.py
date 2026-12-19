"""circuit-check's bindings of `operations.embedding`: the whole table traced whole (64 rows), as a tree of gathers (1100 rows),
and a rank's slice."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import embedding as E

    return [
        bind(E.TokenEmbedding, rows=64, width=16, start=None),
        bind(E.TokenEmbedding, rows=1100, width=2, start=None),
        bind(E.TokenEmbedding, rows=16, width=2, start=16),
        bind(E.EmbeddingPositionMask, width=4),
        bind(E.DraftEmbeddingNorm, width=64, block=64, warps=1),
    ]
