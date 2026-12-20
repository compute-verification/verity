"""Untimed first-token diagnostics on the stock engine after all performance trials."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import NamedTuple

from benchmarks import workload
from benchmarks.serving.client import Transport
from benchmarks.serving.emissions import token_digest
from benchmarks.serving.traffic import Traffic, Workload, engine_groups, passes


class Choice(NamedTuple):
    digest: str
    gap: float


def choice(response: dict) -> Choice:
    """Read the selected ID and runner-up without relying on JSON object ordering or decoded text."""
    (item,) = response["choices"]
    (token,) = item["token_ids"]
    usage = response["usage"]["completion_tokens"]
    if type(token) is not int or token < 0 or type(usage) is not int or usage != 1:
        raise ValueError("expected one completion token")
    key = f"token_id:{token}"
    probs = item["logprobs"]
    (top,), (score,), (label,) = probs["top_logprobs"], probs["token_logprobs"], probs["tokens"]
    if (label != key or not isinstance(top, dict) or key not in top or len(top) < 2
            or any(not re.fullmatch(r"token_id:(?:0|[1-9][0-9]*)", k) for k in top)
            or any(type(v) not in (int, float) or not math.isfinite(v) or not -9999 < v <= 0
                   for v in [score, *top.values()]) or score != top[key]):
        raise ValueError("missing or inconsistent top log probabilities")
    gap = score - max(value for name, value in top.items() if name != key)
    if gap < 0:
        raise ValueError("greedy selection below another candidate")
    return Choice(token_digest([[token]]), gap)


def validate(group: Sequence[Workload], policy: str, rate: float) -> None:
    if policy != "isolated" or rate or len(engine_groups(group)) != 1:
        raise ValueError("--probe-margins requires one isolated unpaced engine")
    for w in group:
        shape = workload.SPELLED.fullmatch(w.dataset)
        if not shape or w.offered_rate or shape[3] or shape[4] != "1" or shape[5] or group.count(w) < 2:
            raise ValueError("--probe-margins requires repeated fixed RxPx1 workloads")


def probe(server: Transport, traffic: Traffic, group: Sequence[Workload], rows: list[dict]) -> dict:
    """Compare each request with the same position on earlier passes. Never retain scores or IDs."""
    validate(group, traffic.prefix_policy, traffic.rate)
    first: dict[str, list[Choice]] = {}
    gaps: dict[str, list[float]] = defaultdict(list)
    flips: dict[str, list[float]] = defaultdict(list)
    disagreements: dict[str, int] = defaultdict(int)
    # Full responses expose candidate IDs. Rebuild timed inputs before changing the response format.
    diagnostic = replace(traffic, response_mode="full")
    for (w, repeat), row in zip(passes(group), rows, strict=True):
        requests, _, evidence = traffic.prepare(w, repeat, warmup=False)
        if (row.get("pass") is not True or row.get("name") != w.name or row.get("repeat") != repeat
                or row.get("requests_sha256") != evidence["requests_sha256"]):
            raise ValueError("probe inputs do not match timed pass")
        bodies, _, _ = diagnostic.prepare(w, repeat + len(group), warmup=False)
        for body, original in zip(bodies, requests, strict=True):
            expected = {k: v for k, v in original.items() if k not in ("stream", "stream_options", "cache_salt")}
            if (body["cache_salt"] == original["cache_salt"] or body != dict(expected, cache_salt=body["cache_salt"])
                    or body.get("temperature") != 0 or body["max_tokens"] != 1):
                raise ValueError("probe changes sampling or input")
            body.update(logprobs=2, return_tokens_as_token_ids=True)
        with ThreadPoolExecutor(min(w.concurrency, len(bodies))) as pool:
            current = [choice(response) for response in pool.map(server.post, bodies)]
        reference = first.setdefault(w.name, current)
        for previous, observed, timed in zip(reference, current, row["outputs"], strict=True):
            gaps[w.name].append(observed.gap)
            disagreements[w.name] += observed.digest != timed
            if previous.digest != observed.digest:
                flips[w.name].extend((previous.gap, observed.gap))
    return {name: {"observations": len(values), "different_from_timed": disagreements[name],
                   "changes_from_first_probe": len(flips[name]) // 2,
                   "min_gap": min(values), "max_gap": max(values),
                   "max_gap_in_changed_pairs": max(flips[name], default=None)}
            for name, values in gaps.items()}
