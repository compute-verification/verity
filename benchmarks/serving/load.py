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
    max_chunk_gap_s: float | None = None

    def __post_init__(self) -> None:
        for name, limit in vars(self).items():
            if name == "max_chunk_gap_s" and limit is None:
                continue
            if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                raise ValueError(f"{name} must be finite and positive")


def assess(rows: Sequence[dict], limits: Limits) -> dict[str, Any]:
    """Screen paired, validated windows. Late dispatch makes server attribution inconclusive."""
    issues, misses, rates, growth = [], [], [], []
    if len(rows) < 3:
        issues.append("need at least three matched repeats")
    budgets = [
        ("window_ttft_p95_s", limits.ttft_s, "p95 first token"),
        ("window_tpot_p95_s", limits.tpot_s, "p95 decode"),
    ]
    if limits.max_chunk_gap_s is not None:
        budgets.append(("window_max_chunk_gap_s", limits.max_chunk_gap_s, "maximum chunk gap"))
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
        else:
            waiting = values["window_waiting_start"]
            remaining = values["window_waiting_end"]
            if waiting:
                delay = values.get("window_carry_dispatch_lag_max_s")
                if type(delay) not in (float, int) or not 0 < delay <= limits.dispatch_s:
                    issues.append(f"{label} missing or late dispatch from opening queue")
            if remaining > waiting:
                issues.append(f"{label} client queue grew")
            if values["window_outstanding_end"] - remaining > values["window_outstanding_start"] - waiting:
                growth.append(f"{label} more requests in flight at window end")
        for metric, budget, description in budgets:
            latency = values.get(metric)
            if type(latency) not in (float, int) or not math.isfinite(latency) or latency < 0:
                issues.append(f"{label} missing or invalid {description}")
            elif latency > budget:
                misses.append(f"{label} {description}")
        rates.append(values["window_tokens_per_s"])
        if not rates[-1] or not values["window_completed"]:
            issues.append(f"{label} no delivery or completed requests")
    # In-flight growth alone cannot establish overload, but it cannot erase a valid latency miss.
    if issues or (growth and not misses):
        return {"status": "inconclusive", "issues": issues + growth, "latency_misses": misses}
    if misses:
        return {"status": "missed", "latency_misses": misses, "in_flight_growth": growth}
    return {"status": "within limits", "median_tokens_per_s": median(rates), "repeats": len(rows)}
