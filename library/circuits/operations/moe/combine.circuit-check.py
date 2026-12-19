"""circuit-check's bindings of `operations.moe.combine`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.moe import combine as CB

    return [*[bind(CB.ExpertCombine, TOPK=8, H=8, ROUTINE=routine) for routine in CB.ROUTINES],
            bind(CB.SharedExpertCombine, H=8, SCALE=1.8)]
