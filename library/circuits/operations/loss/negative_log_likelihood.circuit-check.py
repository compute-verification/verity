"""circuit-check's bindings of `operations.loss.negative_log_likelihood`, at the least rows the reduce kernel runs at, with and without the mean."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import negative_log_likelihood as L

    return [bind(L.NllLoss, rows=16, width=12288, reduction="mean"), bind(L.NllLoss, rows=16, width=12288, reduction="sum")]
