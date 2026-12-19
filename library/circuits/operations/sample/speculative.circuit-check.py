"""circuit-check's bindings of `operations.sample.speculative`, at the smallest statics that run each mode."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """Each mode on its tokens at one and three drafts and on rows of 200 (three full groups of 64 and a remainder); the
    recovered token on a row of 200, with its groups of 8 and 64."""
    from verity.circuits.defs import bind

    from operations.sample import speculative as P

    return [
        *(bind(P.SpeculativeAccept, K=k, MODE=m, V=None) for m in ("greedy", "rejection") for k in (1, 3)),
        *(bind(P.SpeculativeAccept, K=3, MODE=m, V=200) for m in ("greedy", "rejection")),
        bind(P.SpeculativeRecoveredToken, V=200),
        *(bind(P.RecoveredScoreGroup, G=g) for g in (8, 64)),
    ]
