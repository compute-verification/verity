"""circuit-check's bindings of `operations.optimizer.sgd`, at the smallest statics that run each choice."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.optimizer import sgd as S

    return [
        bind(S.SgdStep, width=4, contraction="fma"),
        bind(S.SgdStep, width=4, contraction="mul_add"),
        bind(S.SgdStepScalar),
    ]
