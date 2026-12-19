"""circuit-check's bindings of `operations.sample.stochastic`: the Gumbel select at two lanes and at a full group plus a
remainder, the temperature, a nucleus stats block, its setup at both offset counts."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.sample import stochastic as S

    return [
        bind(S.Sample, width=2, noise="gumbel", temperature="none", nucleus="none"),
        bind(S.Sample, width=65, noise="gumbel", temperature="none", nucleus="none"),
        bind(S.SampleTemperature, width=1, greedy="computed"),
        bind(S.SampleTemperature, width=3, greedy="given"),
        bind(S.SampleNucleusHead, lanes=8, first=False),
        bind(S.SampleSetup, offsets=2),
        bind(S.SampleSetup, offsets=64),
    ]
