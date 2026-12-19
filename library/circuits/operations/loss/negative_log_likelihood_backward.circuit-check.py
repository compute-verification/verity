"""circuit-check's bindings of `operations.loss.negative_log_likelihood_backward`, with and without the mean."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import negative_log_likelihood_backward as L

    return [bind(L.NegativeLogLikelihoodBackward, aggregation="mean"), bind(L.NegativeLogLikelihoodBackward, aggregation="sum")]
