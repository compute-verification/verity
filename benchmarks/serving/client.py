"""Client-side scheduling and measurement. No engine, recorder or checkpoint dependencies."""
from __future__ import annotations

import json
import math
import time
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, NamedTuple, Protocol

from benchmarks.serving import emissions, streaming
from benchmarks.serving.protocol import Window
from benchmarks.serving.telemetry import quantile, server_metrics


class Transport(Protocol):
    def post(self, body: Mapping[str, Any], *, window: Window | None = None) -> dict: ...


class Sample(NamedTuple):
    sent: float
    end: float
    lag: float
    response: dict

    @property
    def tokens(self) -> int:
        return self.response["usage"]["completion_tokens"]


def summary(served: Sequence[tuple[float, int]], wall_s: float) -> dict[str, float]:
    """An arm's figures from each request's (latency in seconds, output tokens) and the pass's wall time."""
    latencies = [s for s, _ in served]
    tokens = sum(n for _, n in served)
    return {"requests": len(served), "output_tokens": tokens, "wall_s": wall_s, "tokens_per_s": tokens / wall_s,
            "latency_p50_s": quantile(latencies, 0.5), "latency_p90_s": quantile(latencies, 0.9),
            "latency_max_s": max(latencies)}


def post(port: int, body: Mapping[str, Any], *, window: Window | None = None) -> dict:
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=3600) as r:  # noqa: S310
        return streaming.completion(r, window=window) if body.get("stream") else json.loads(r.read())


def drive(server: Transport, requests: Sequence[Mapping[str, Any]], concurrency: int,
          arrivals: Sequence[float] | None = None, *, window: Window | None = None) -> tuple[dict[str, float], list[str]]:
    """Under offered load, latency includes waiting for a free client. Never rebase a late request."""
    if not requests:
        raise ValueError("empty serving workload")
    if arrivals is not None and (len(arrivals) != len(requests) or
                                 any(not math.isfinite(t) or t < 0 or (i and t < arrivals[i - 1])
                                     for i, t in enumerate(arrivals))):
        raise ValueError("expected one finite ordered arrival per request")

    streamed = bool(requests[0].get("stream"))
    if any(bool(r.get("stream")) != streamed for r in requests):
        raise ValueError("mixed response modes in one pass")

    if window is not None:
        if not streamed or arrivals is None:
            raise ValueError("measurement window needs scheduled streaming traffic")
        window.check_arrivals(arrivals)

    def one(i: int) -> Sample:
        due = None if arrivals is None else start + arrivals[i]
        sent = time.monotonic()
        got = server.post(requests[i]) if bounds is None else server.post(requests[i], window=bounds)
        end = time.monotonic()
        return Sample(sent, end, 0.0 if due is None else sent - due, got)

    with ThreadPoolExecutor(min(concurrency, len(requests))) as pool:
        start = time.monotonic()
        bounds = window.shifted(start) if window else None
        if arrivals is None:
            served = list(pool.map(one, range(len(requests))))
        else:
            # Only the producer sleeps. Future arrivals consume no worker threads.
            pending = []
            for i, offset in enumerate(arrivals):
                if (delay := start + offset - time.monotonic()) > 0:
                    time.sleep(delay)
                pending.append(pool.submit(one, i))
            served = [future.result() for future in pending]
        wall = time.monotonic() - start
    outputs = []
    for i, (body, sample) in enumerate(zip(requests, served, strict=True)):
        try:
            outputs.append(fingerprint(sample, body))
        except ValueError as e:
            raise ValueError(f"request {i}: {e}") from e
    figures = summary([(s.end - s.sent + s.lag, s.tokens) for s in served], wall)
    figures.update(server_metrics([s.response for s in served]))
    if arrivals is not None:
        lags = [s.lag for s in served]
        figures.update(last_arrival_s=arrivals[-1], dispatch_lag_p90_s=quantile(lags, 0.9),
                       dispatch_lag_max_s=max(lags), http_p90_s=quantile([s.end - s.sent for s in served], 0.9))
    if streamed:
        figures.update(stream_metrics(served))
    if window is not None and arrivals is not None:
        figures.update(window_metrics(served, arrivals, start, window))
    return figures, outputs


def fingerprint(sample: Sample, body: Mapping[str, Any] | None = None) -> str:
    """Validate and hash every choice after the measured interval."""
    ids = [c.get("token_ids") for c in sample.response.get("choices", ())]
    if (not ids or any(not isinstance(row, list) or not row or any(type(t) is not int or t < 0 for t in row)
                       for row in ids) or type(sample.tokens) is not int or sum(map(len, ids)) != sample.tokens):
        raise ValueError("missing or inconsistent completion token IDs")
    if body is not None:
        if len(ids) != body.get("n", 1):
            raise ValueError("unexpected number of completion choices")
        limit = body.get("max_tokens")
        fixed = body.get("ignore_eos") is True and not body.get("stop") and not body.get("stop_token_ids")
        if limit is not None:
            for row in ids:
                if len(row) > limit or (fixed and len(row) != limit):
                    expected = "exactly" if fixed else "at most"
                    raise ValueError(f"expected {expected} {limit} completion tokens, got {len(row)}")
    return emissions.token_digest(ids)


def stream_metrics(samples: Sequence[Sample]) -> dict[str, float]:
    """One TTFT per request and one mean decode interval per multi-token response."""
    first, decode = [], []
    chunks, gap = 0, 0.0
    for sample in samples:
        t: streaming.Timing = sample.response["stream_timing"]
        if not sample.sent <= t.first <= t.last <= sample.end:
            raise ValueError("token timestamps outside the HTTP request")
        first.append(t.first - sample.sent + sample.lag)
        if sample.tokens > 1:
            decode.append((t.last - t.first) / (sample.tokens - 1))
        chunks += t.chunks
        gap = max(gap, t.max_gap)
    result = {"ttft_p95_s": quantile(first, 0.95), "tpot_requests": len(decode),
              "max_chunk_gap_s": gap, "token_chunks": chunks}
    if decode:
        result["tpot_p95_s"] = quantile(decode, 0.95)
    return result


def window_metrics(samples: Sequence[Sample], arrivals: Sequence[float], origin: float,
                   window: Window) -> dict[str, float]:
    """Count events by delivery time and latency by scheduled arrival, including responses finishing late."""
    bounds = window.shifted(origin)
    cohort = []
    delivered = finished = outstanding = 0
    waiting_start = waiting_end = dispatched = 0
    waiting_seconds = active_seconds = carry_lag = 0.0
    for sample, arrival in zip(samples, arrivals, strict=True):
        n = sample.response["stream_timing"].window_tokens
        if type(n) is not int or not 0 <= n <= sample.tokens:
            raise ValueError("missing or invalid window token count")
        delivered += n
        finished += bounds.contains(sample.end)
        dispatched += bounds.contains(sample.sent)
        if arrival < window.start and sample.sent >= bounds.start:
            waiting_start += 1
            carry_lag = max(carry_lag, sample.lag)
        waiting_end += arrival < window.end and sample.sent >= bounds.end
        # Integrate occupancy from exact transition times, including requests spanning both edges.
        waiting_seconds += max(0.0, min(sample.sent, bounds.end) - max(origin + arrival, bounds.start))
        active_seconds += max(0.0, min(sample.end, bounds.end) - max(sample.sent, bounds.start))
        outstanding += arrival < window.start and sample.end >= bounds.start
        if window.contains(arrival):
            cohort.append(sample)
    if not cohort:
        raise ValueError("no arrivals in measurement window")
    duration = window.end - window.start
    metrics = dict(arrivals=len(cohort), completed=finished, tokens=delivered, tokens_per_s=delivered / duration,
                   carry_dispatch_lag_max_s=carry_lag, dispatched=dispatched,
                   waiting_start=waiting_start, waiting_end=waiting_end,
                   mean_waiting=waiting_seconds / duration, mean_in_flight=active_seconds / duration,
                   outstanding_start=outstanding, outstanding_end=outstanding + len(cohort) - finished,
                   dispatch_lag_max_s=max(s.lag for s in cohort), cohort_tokens=sum(s.tokens for s in cohort))
    metrics.update(stream_metrics(cohort))
    metrics.update(server_metrics([s.response for s in cohort]))
    return {"window_" + k: v for k, v in metrics.items()}
