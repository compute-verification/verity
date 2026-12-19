"""circuit-check's bindings of `operations.sample.speculative`, at the smallest statics that run each mode."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """Each mode on its tokens at one and three drafts and on rows of 200 (three full groups of 64 and a remainder); the
    recovered token and the target probability on a row of 200, with their groups of 8 and 64."""
    from verity.circuits.defs import bind

    from operations.sample import speculative as P

    return [
        *(bind(P.SpeculativeAccept, draft_count=k, mode=m, width=None) for m in ("greedy", "rejection") for k in (1, 3)),
        *(bind(P.SpeculativeAccept, draft_count=3, mode=m, width=200) for m in ("greedy", "rejection")),
        bind(P.SpeculativeRecoveredToken, width=200),
        *(bind(P.SpeculativeRecoveredTokenGroup, size=g) for g in (8, 64)),
        bind(P.SpeculativeTargetProbability, width=200),
        *(bind(P.SpeculativeTargetProbabilityGroup, size=g) for g in (8, 64)),
        bind(P.SpeculativeTargetProbabilityXor, groups=4),
    ]
