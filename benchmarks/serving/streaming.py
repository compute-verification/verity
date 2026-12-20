"""Single-choice vLLM completion streams. Use token-bearing events as the client clock."""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

from benchmarks.serving.protocol import Window


class Timing(NamedTuple):
    """Client monotonic timestamps for generated IDs. Headers and trailing usage have no token time."""
    first: float
    last: float
    max_gap: float
    chunks: int
    window_tokens: int | None = None


def completion(lines: Iterable[bytes], clock: Callable[[], float] = time.monotonic, *,
               window: Window | None = None) -> dict[str, Any]:
    """Consume the pinned server's single-line SSE events and normalize IDs to the nonstreaming shape."""
    tokens: list[int] = []
    first = last = None
    max_gap = 0.0
    chunks = 0
    delivered = 0
    finished = False
    usage = metrics = None
    for line in lines:
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ValueError("expected a vLLM data event")
        data = line[5:].strip()
        if data == b"[DONE]":
            if (first is None or last is None or not finished or usage is None
                    or usage.get("completion_tokens") != len(tokens)):
                raise ValueError("incomplete stream or inconsistent completion token IDs")
            return {"choices": [{"token_ids": tokens}], "usage": usage, "metrics": metrics,
                    "stream_timing": Timing(first, last, max_gap, chunks, delivered if window else None)}
        event = json.loads(data)
        choices = event.get("choices")
        if "error" in event or not isinstance(choices, list) or usage is not None:
            raise ValueError("failed or unexpected completion event")
        if not choices:
            usage = event.get("usage")
            metrics = event.get("metrics")
            if not finished or not isinstance(usage, dict) or type(usage.get("completion_tokens")) is not int:
                raise ValueError("expected final completion usage")
            continue
        if finished or len(choices) != 1 or choices[0].get("index") != 0:
            raise ValueError("expected a single unfinished choice")
        choice = choices[0]
        ids = choice.get("token_ids")
        if not isinstance(ids, list):
            raise ValueError("stream lacks token IDs")
        if ids:
            now = clock()
            if last is None:
                first = now
            else:
                max_gap = max(max_gap, now - last)
            last = now
            if window is not None and window.contains(now):
                delivered += len(ids)
            chunks += 1
            tokens.extend(ids)
        reason = choice.get("finish_reason")
        if reason is not None:
            if reason not in ("length", "stop"):
                raise ValueError("unsuccessful streamed completion")
            finished = True
    raise ValueError("completion stream ended before [DONE]")
