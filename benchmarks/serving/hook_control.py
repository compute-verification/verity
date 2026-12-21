"""One-way, same-engine diagnostic. Hooks stay installed while trace writing is deferred."""
from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from benchmarks.serving.client import Transport, drive
from benchmarks.serving.comparison import medians, trial_cost
from benchmarks.serving.evidence import has_request_digests, repeat_issues, trials
from benchmarks.serving.protocol import Window
from benchmarks.serving.traffic import Traffic, Workload, engine_groups, passes


def validate(group: Sequence[Workload], prefix_policy: str, warmup: bool) -> None:
    if not warmup or prefix_policy != "isolated":
        raise ValueError("--hook-control needs warmup and isolated prefixes")
    if len(engine_groups(group)) != 1 or min(Counter(group).values()) < 2:
        raise ValueError("--hook-control needs one boundary interval and at least two repeats per workload")


def measure(server: Transport, traffic: Traffic, group: Sequence[Workload], window: Window | None) -> list[dict]:
    """Use disjoint salt indices, preserving the request bodies and schedule before isolation."""
    rows = []
    for w, repeat in passes(group):
        index = repeat + len(group)
        warm, offsets, warm_inputs = traffic.prepare(w, index, warmup=True)
        requests, arrivals, inputs = traffic.prepare(w, index, warmup=False)
        start = time.monotonic()
        drive(server, warm, w.concurrency, offsets)
        elapsed = time.monotonic() - start
        served, outputs = drive(server, requests, w.concurrency, arrivals, window=window)
        rows.append({"name": w.name, "workload": w._asdict(), "repeat": repeat, "pass": True,
                     "warmup_s": elapsed, **warm_inputs, **inputs, "served": served, "outputs": outputs})
    return rows


def diagnostic(before: list[dict], after: list[dict], provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Fixed order can confound the estimate. Report only a complete, token-stable series."""
    def order(rows: list[dict]) -> list[tuple[str, int]]:
        return [(r["name"], r.get("repeat", -1)) for r in rows]

    if not before or order(before) != order(after):
        return {"issues": ["incomplete or reordered recording"]}
    left, right = (trials({"workloads": rows}) for rows in (before, after))
    result: dict[str, Any] = {}
    for name, controls in left.items():
        recorded = right[name]
        series = controls + recorded
        issues = repeat_issues(series, isolated=True)
        if [r.get("repeat") for r in controls] != list(range(len(controls))):
            issues.append("missing or reordered repeats")
        if len(controls) < 2 or not all(map(has_request_digests, series)):
            issues.append("missing repeats or request fingerprints")
        if any(not r.get("recorded_requests") or len(r["recorded_requests"]) != (r.get("served") or {}).get("requests")
               for r in recorded):
            issues.append("missing recorded request evidence")
        pairs = []
        if not issues:
            for a, b in zip(controls, recorded, strict=True):
                try:
                    pairs.append(trial_cost(a["served"], b["served"], provenance))
                except (TypeError, ValueError) as e:
                    issues.append(f"trial {a['repeat']} {e}")
        result[name] = {"issues": issues} if issues else {"pairs": pairs, "median": medians(pairs)}
    return result
