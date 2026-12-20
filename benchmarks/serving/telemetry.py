"""Aggregate optional vLLM completion telemetry outside the client measurement interval."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any


DIAGNOSTICS = {"off": {}, "on": {"enable_prompt_tokens_details": True, "enable_per_request_metrics": True}}


def quantile(xs: Sequence[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _counts(total: Any, part: Any, label: str) -> tuple[int, int]:
    if type(total) is not int or type(part) is not int or not 0 <= part <= total:
        raise ValueError(f"invalid {label} counts")
    return total, part


def server_metrics(responses: Sequence[dict]) -> dict[str, float]:
    """Expose coverage per signal. Only complete populations yield totals, rates and percentiles."""
    times: dict[str, list[float]] = {"queue_time_ms": [], "time_to_first_token_ms": []}
    prompt = cached = cache_rows = drafted = accepted = draft_rows = 0
    for response in responses:
        usage = response["usage"]
        details = usage.get("prompt_tokens_details")
        metrics = response.get("metrics")
        if details is None:
            details = {}
        if metrics is None:
            metrics = {}
        if not isinstance(details, dict) or not isinstance(metrics, dict):
            raise ValueError("invalid server telemetry")
        if details.get("cached_tokens") is not None:
            n, hits = _counts(usage.get("prompt_tokens"), details["cached_tokens"], "prompt cache")
            prompt += n
            cached += hits
            cache_rows += 1
        for name, values in times.items():
            if (value := metrics.get(name)) is not None:
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid server {name}")
                values.append(value / 1000)
        spec = metrics.get("speculative_decoding")
        if spec is not None:
            if not isinstance(spec, dict):
                raise ValueError("invalid speculative decoding metrics")
            n, hits = _counts(spec.get("num_draft_tokens"), spec.get("num_accepted_draft_tokens"), "draft")
            drafted += n
            accepted += hits
            draft_rows += 1

    count = len(responses)
    result: dict[str, float] = {"server_cache_requests": cache_rows, "server_draft_requests": draft_rows}
    for name, key in (("queue_time_ms", "queue"), ("time_to_first_token_ms", "scheduled_to_first_token")):
        values = times[name]
        result[f"server_{key}_requests"] = len(values)
        if values and len(values) == count:
            result[f"server_{key}_p95_s"] = quantile(values, .95)
    if cache_rows and cache_rows == count:
        result.update(server_prompt_tokens=prompt, server_cached_tokens=cached)
        if prompt:
            result["server_cached_fraction"] = cached / prompt
    if draft_rows and draft_rows == count:
        result.update(server_draft_tokens=drafted, server_accepted_draft_tokens=accepted)
        if drafted:
            result["server_draft_acceptance"] = accepted / drafted
    return result


def differences(base: dict, arm: dict) -> dict[str, float]:
    """Compare only fully observed metrics. Derive fractions from counts in the archive."""
    result: dict[str, float] = {}
    for key in ("queue", "scheduled_to_first_token"):
        timing = f"server_{key}_p95_s"
        if all(row.get(f"server_{key}_requests") == row["requests"] for row in (base, arm)):
            values = [row.get(timing) for row in (base, arm)]
            if any(type(t) not in (float, int) or not math.isfinite(t) or t < 0 for t in values):
                raise ValueError(f"invalid {timing}")
            result[f"server_{key}_p95_delta_s"] = values[1] - values[0]
    for key, total, part, name in (("cache", "prompt", "cached", "cached_fraction"),
                                    ("draft", "draft", "accepted_draft", "draft_acceptance")):
        if not all(row.get(f"server_{key}_requests") == row["requests"] for row in (base, arm)):
            continue
        (n, a), (m, b) = [_counts(row.get(f"server_{total}_tokens"), row.get(f"server_{part}_tokens"), key)
                          for row in (base, arm)]
        if key == "cache" and n != m:
            raise ValueError("different server prompt token counts")
        if n and m:
            result[f"server_{name}_delta"] = b / m - a / n
    return result
