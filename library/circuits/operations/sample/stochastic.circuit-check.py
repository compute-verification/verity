"""circuit-check's bindings of `operations.sample.stochastic`: the Gumbel select at two lanes and at a full group plus a
remainder, its setup at both offset counts, and the softmax's steps and lanes."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.sample import stochastic as S

    return [
        bind(S.Sample, width=2, noise="gumbel"),
        bind(S.Sample, width=65, noise="gumbel"),
        bind(S.SampleSetup, offsets=2),
        bind(S.SampleSetup, offsets=64),
        bind(S.SoftmaxStep, fold="max"),
        bind(S.SoftmaxStep, fold="sum"),
        bind(S.SoftmaxElement),
        bind(S.SoftmaxLane, vectors=2, tail=3, fold="max"),
        bind(S.SoftmaxLane, vectors=2, tail=4, fold="max"),
        bind(S.SoftmaxLane, vectors=3, tail=1, fold="max"),
    ]
