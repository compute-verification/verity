"""circuit-check's bindings of `operations.softmax`: the warp kernel at 6 (one element a lane), the block kernel's steps and
lanes."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import softmax as S

    return [
        bind(S.Softmax, width=6),
        bind(S.SoftmaxStep, fold="max"),
        bind(S.SoftmaxStep, fold="sum"),
        bind(S.SoftmaxElement),
        bind(S.SoftmaxLane, vectors=2, tail=3, fold="max"),
        bind(S.SoftmaxLane, vectors=2, tail=4, fold="max"),
        bind(S.SoftmaxLane, vectors=3, tail=1, fold="max"),
    ]
