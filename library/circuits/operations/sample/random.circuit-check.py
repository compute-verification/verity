"""circuit-check's bindings of `operations.sample.random`: each element, the rounds at every width, the stream key and lane,
the offset at the old pins' launches and one row a distribution at two elements."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.sample import random as P

    launches = [(1100, 1, 256), (300, 4, 512), (600, 1, 256)]
    return [
        *[bind(P.PhiloxElement, distribution=d) for d in ("uniform", "uniform_nonzero", "exponential", "uniform_double")],
        *[bind(P.PhiloxRounds, words=w) for w in (1, 2, 3, 4)],
        bind(P.PhiloxCounters, calls=1),
        bind(P.PhiloxCounters, calls=2),
        bind(P.PhiloxKeys),
        P.PhiloxStreamKey,
        bind(P.PhiloxLane, distribution="gumbel"),
        *[bind(P.PhiloxOffset, count=n, distribution=d, multiprocessors=m, threads_per_multiprocessor=t)
          for d in ("uniform", "uniform_double") for n, m, t in launches],
        *[bind(P.Philox, count=2, distribution=d, multiprocessors=1, threads_per_multiprocessor=256)
          for d in ("uniform", "exponential", "uniform_double")],
    ]
