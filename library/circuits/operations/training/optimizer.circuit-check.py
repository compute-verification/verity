"""circuit-check's bindings of `operations.training.optimizer`, at the smallest statics that run each choice."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """AdamW's step of one element under both contractions, with and without the bf16 copy (at width 4 each is past
    `targets.MAX_GATES`); SGD's of four under both; both steps' host scalars; the clip over a strided and a vectorized tensor,
    a tile lane's 32 squares and a thread's sum of two tile partials."""
    from verity.circuits.defs import bind

    from operations.training import optimizer as O

    return [
        bind(O.AdamWStep, width=1, contraction="fma", copy="bf16"),
        bind(O.AdamWStep, width=1, contraction="mul_add", copy="bf16"),
        bind(O.AdamWStep, width=1, contraction="fma", copy=None),
        bind(O.SgdStep, width=4, contraction="fma"),
        bind(O.SgdStep, width=4, contraction="mul_add"),
        bind(O.AdamWStepScalars),
        bind(O.SgdStepScalar),
        bind(O.GradientNormClip, widths=(3, 4)),
        bind(O.GradientNormClipSquares, width=32),
        bind(O.GradientNormClipThread, width=2),
    ]
