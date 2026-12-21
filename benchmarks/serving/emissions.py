"""Connect ordered HTTP outputs to recorder-local request numbers without publishing prompts."""
from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any


class Mismatch(ValueError):
    """A stable failure category for the summary and separate local detail."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason


def token_digest(choices: Sequence[Sequence[int]]) -> str:
    """Same encoding for an HTTP response and its emitted token sequence."""
    return "tokens:" + hashlib.sha256(json.dumps(choices).encode()).hexdigest()


def bind(layout: Any, requests: Sequence[Mapping[str, Any]], outputs: Sequence[str], controls: int) -> list[int]:
    """Match by tokenized prompt, independent of scheduler order. Identical pairs are interchangeable."""
    pending: dict[tuple[int, ...], list[int]] = defaultdict(list)
    if not requests or len(requests) != len(outputs):
        raise Mismatch("missing-completions", "missing HTTP completions")
    for i, body in enumerate(requests):
        prompt = tuple(body["prompt"])
        if pending[prompt] and outputs[pending[prompt][0]] != outputs[i]:
            raise Mismatch("ambiguous-prompt", "ambiguous HTTP completions for a repeated prompt")
        pending[prompt].append(i)

    order = [-1] * len(requests)
    for number in range(controls, controls + len(requests)):
        prompt = tuple(layout.read_prompt(number).tolist())
        if not pending.get(prompt):
            raise Mismatch("prompt-mismatch", f"recorded request {number} has no matching HTTP prompt")
        i = pending[prompt].pop()
        tokens = layout.read_emitted(number)[:, 1].tolist()
        if not tokens or token_digest([tokens]) != outputs[i]:
            raise Mismatch("emission-mismatch", f"HTTP completion {i} differs from emitted IDs of recorded request {number}")
        order[i] = number
    return order


def verify(directory: Path, record: Mapping[str, Any], counts: Mapping[int, int], *,
           resume_every: int | None = None) -> None:
    """Recheck the posted (step, token) files without the private prompts or engine dependencies."""
    order = record.get("recorded_requests")
    outputs = record.get("outputs")
    controls = record.get("boundary_tokens", 0)
    n = record["served"].get("requests")
    if (type(n) is not int or n <= 0 or not isinstance(order, list) or len(order) != n or
            not isinstance(outputs, list) or len(outputs) != n or any(type(i) is not int for i in order) or
            sorted(order) != list(range(controls, controls + n))):
        raise ValueError("missing or invalid HTTP to recorder request mapping")
    expected = dict(zip(order, outputs, strict=True))
    observed: Counter[int] = Counter()
    emitted = directory / "emitted"
    for number in range(controls + n):
        raw = (emitted / str(number)).read_bytes()
        if not raw or len(raw) % 8:
            raise ValueError(f"empty or truncated emissions for request {number}")
        pairs = list(struct.iter_unpack("<II", raw))
        if any(a[0] > b[0] for a, b in pairwise(pairs)):
            raise ValueError(f"out-of-order emissions for request {number}")
        if number < controls:
            if len(pairs) != 1 or pairs[0][0] != number:
                raise ValueError(f"unexpected boundary request {number}")
        elif token_digest([[token for _, token in pairs]]) != expected[number]:
            raise ValueError(f"emitted IDs differ from HTTP completion for recorded request {number}")
        elif resume_every is not None and pairs[0][0] // resume_every == pairs[-1][0] // resume_every:
            raise ValueError(f"request {number} emitted tokens in only one replay block")
        observed.update(step for step, _ in pairs)
    # The poke closing this epoch may have arrived, but runs only in the next epoch.
    for path in emitted.iterdir():
        if (not path.name.isdecimal() or str(int(path.name)) != path.name or
                (int(path.name) >= controls + n and path.stat().st_size)):
            raise ValueError("unexpected emissions outside the measured requests")
    if observed != Counter(counts):
        raise ValueError("emitted step counts differ from replay")
