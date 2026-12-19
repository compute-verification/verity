"""circuit-check's bindings of `operations.moe.combine`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.moe import combine as CB

    return [*[bind(CB.ExpertCombine, k=8, width=8, routine=routine) for routine in CB.ROUTINES],
            bind(CB.SharedExpertCombine, width=8, scale=1.8)]
