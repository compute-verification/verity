"""Evaluate one offered load against predeclared limits. No engine or transport dependencies."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import Any


@dataclass(frozen=True, kw_only=True)
class Limits:
    """Seconds. The client dispatch budget is distinct from either service latency limit."""

    ttft_s: float
    tpot_s: float
    dispatch_s: float

    def __post_init__(self) -> None:
        for name, limit in vars(self).items():
            if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                raise ValueError(f"{name} must be finite and positive")


def assess(rows: Sequence[dict], limits: Limits) -> dict[str, Any]:
    """Screen paired, validated windows. Late dispatch makes server attribution inconclusive."""
    issues, misses, rates = [], [], []
    if len(rows) < 3:
        issues.append("need at least three matched repeats")
    for i, row in enumerate(rows):
        label = f"trial {i}"
        values = row["served"]
        if not values.get("window_tpot_requests"):
            issues.append(f"{label} no multi-token arrivals")
            continue
        lag = values.get("window_dispatch_lag_max_s")
        if type(lag) not in (float, int) or not 0 <= lag <= limits.dispatch_s:
            issues.append(f"{label} missing or late client dispatch")
        if any(k not in values for k in ("window_waiting_start", "window_waiting_end", "window_dispatched")):
            issues.append(f"{label} missing client queue evidence")
        elif values["window_waiting_end"] > values["window_waiting_start"]:
            issues.append(f"{label} client queue grew")
        if values["window_outstanding_end"] > values["window_outstanding_start"]:
            issues.append(f"{label} more unfinished requests at window end")
        if values["window_ttft_p95_s"] > limits.ttft_s:
            misses.append(f"{label} p95 first token")
        if values["window_tpot_p95_s"] > limits.tpot_s:
            misses.append(f"{label} p95 decode")
        rates.append(values["window_tokens_per_s"])
        if not rates[-1] or not values["window_completed"]:
            issues.append(f"{label} no delivery or completed requests")
    if issues:
        return {"status": "inconclusive", "issues": issues, "latency_misses": misses}
    if misses:
        return {"status": "missed", "latency_misses": misses}
    return {"status": "within limits", "median_tokens_per_s": median(rates), "repeats": len(rows)}
