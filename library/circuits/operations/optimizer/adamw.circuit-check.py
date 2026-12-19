"""circuit-check's bindings of `operations.optimizer.adamw`, at the smallest statics that run each choice."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """The step of one element under both contractions, with and without the bf16 copy (at width 4 each is past
    `targets.MAX_GATES`), and the host scalars."""
    from verity.circuits.defs import bind

    from operations.optimizer import adamw as A

    return [
        bind(A.AdamWStep, width=1, contraction="fma", copy="bf16"),
        bind(A.AdamWStep, width=1, contraction="mul_add", copy="bf16"),
        bind(A.AdamWStep, width=1, contraction="fma", copy=None),
        bind(A.AdamWStepScalars),
    ]
