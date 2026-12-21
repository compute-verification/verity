"""Deterministic serving inputs shared by CPU preflight and live HTTP trials."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

from benchmarks import workload as W
from benchmarks.serving.prompts import Transform, encoder, profile_plan
from benchmarks.serving.protocol import (PREFIX_POLICIES, RESPONSE_MODES, Window, check_rate, isolate,
                                         measurement_window, rate_plan, request_arguments)

WORKLOAD = re.compile(r"([\w-]+)(?::(\w+))?(?:@(\d+))?(?:/(\d+))?")
WORKLOADS = "1x8x2,4x64x16,2x16x24/8,8x64x128@8"
"""The default list, smallest first: one request of 8 prompt tokens decoding 2; four of 64 decoding 16; two crossing
recorder boundaries every 8 steps; eight at once decoding 128."""
EVERY_STEPS = 256


class Workload(NamedTuple):
    """An input dataset's requests (``dataset``, its ``split`` or all of it; `W.SPELLED` ``RxPxO`` for R token requests
    of P prompt tokens decoding O), ``concurrency`` at a time, recorded with a boundary every ``every_steps`` steps;
    written ``DATASET[:SPLIT][@C][/E]``."""

    dataset: str
    split: str
    concurrency: int
    every_steps: int
    offered_rate: float | None = None
    prompt_profile: str = "original"

    @property
    def name(self) -> str:
        suffix = "" if self.offered_rate is None else f"~{self.offered_rate}"
        if self.prompt_profile != "original":
            suffix = f"-{self.prompt_profile}{suffix}"
        return f"{self.dataset}{':' + self.split if self.split else ''}@{self.concurrency}/{self.every_steps}{suffix}"

    def schedule(self, model: str, vocabulary: int, seed: int, rate: float, timing_seed: int) -> W.Workload:
        """Use the shared dataset clock. Arrival offsets are never sent to vLLM."""
        w = W.workload({**W.PARAMETERS, "dataset": self.dataset, "split": self.split,
                        "timing": "rate" if rate else "at-once", "rate": rate, "timing_seed": timing_seed},
                       vocabulary, seed)
        return W.Workload(w.identity, tuple((t, {**body, "model": model, "return_token_ids": True})
                                            for t, body in w.requests))

    def requests(self, model: str, vocabulary: int, seed: int) -> tuple[str, list[dict[str, Any]]]:
        w = self.schedule(model, vocabulary, seed, 0, 0)
        return w.identity, [body for _, body in w.requests]


def engine_groups(listed: Sequence[Workload]) -> dict[int, list[Workload]]:
    """Each recorder boundary interval needs its own engine, in first occurrence order."""
    groups: dict[int, list[Workload]] = {}
    for w in listed:
        groups.setdefault(w.every_steps, []).append(w)
    return groups


def passes(group: Sequence[Workload]) -> Iterator[tuple[Workload, int]]:
    """Occurrence within a shape. Its boundary interval is part of its name, so it belongs to one engine."""
    counts: Counter[str] = Counter()
    for w in group:
        yield w, counts[w.name]
        counts[w.name] += 1


def workloads(text: str, rates: str = "", prompt_profile: str = "original", *,
              require_turnover: bool = False) -> list[Workload]:
    """The comma-separated list ``text``, each entry's concurrency by default all its requests; ValueError naming an
    entry that is not ``DATASET[:SPLIT][@C][/E]`` of an input dataset or `W.SPELLED` and positive integers."""
    import input_datasets

    out = []
    offered = rate_plan(text, rates)
    items = text.split(",")
    profiles = profile_plan(prompt_profile, len(items))
    for i, item in enumerate(items):
        m = WORKLOAD.fullmatch(item.strip())
        if m is None or not all(int(g) > 0 for g in m.groups()[2:] if g is not None):
            raise ValueError(f"workload {item!r}: DATASET[:SPLIT][@CONCURRENCY][/EVERY_STEPS], a dataset's name or "
                             "REQUESTSxPROMPTxOUTPUT, and positive integers")
        name, split, c, e = m.groups()
        s = W.SPELLED.fullmatch(name)
        if profiles[i] != "original" and (s is None or s[2] != "256" or s[3] is not None):
            raise ValueError(f"{profiles[i]} needs a spelled Rx256xO workload")
        if s is not None and split is None:
            if any(s[hi] and int(s[hi]) < int(s[lo]) for lo, hi in ((2, 3), (4, 5))):
                raise ValueError(f"workload {item!r}: a range LO-HI needs LO <= HI")
            count = int(s[1])
        elif "x" in name and name.replace("x", "").replace("-", "").isdigit():
            raise ValueError(f"workload {item!r}: REQUESTSxPROMPTxOUTPUT of positive integers, with no split")
        else:
            try:
                count = len(input_datasets.open(name, split))
            except input_datasets.Refused as err:
                raise ValueError(f"workload {item!r}: {err}") from err
        concurrency = int(c or count)
        if require_turnover and not 2 <= concurrency < count:
            raise ValueError(f"workload {item!r}: turnover needs at least two concurrent requests and more requests than workers")
        out.append(Workload(name, split or "", concurrency, int(e or EVERY_STEPS),
                            offered[i] if offered else None, profiles[i]))
    return out


def resume_workloads(spec: str, every: int) -> str:
    """Set one explicit replay interval across the job. Never replace an existing interval."""
    if every < 1 or "/" in spec:
        raise ValueError("--resume-every needs a positive interval and workloads without /EVERY_STEPS")
    return ",".join(f"{item.strip()}/{every}" for item in spec.split(","))


def limit_concurrency(spec: str, limit: int | None) -> str:
    """Expand a client limit into ordinary @C syntax before planning, hashing or launching any arm."""
    if limit is None:
        return spec
    if limit < 1:
        raise ValueError("--max-concurrency must be positive")
    out = []
    for w in workloads(spec):
        split = f":{w.split}" if w.split else ""
        out.append(f"{w.dataset}{split}@{min(w.concurrency, limit)}/{w.every_steps}")
    return ",".join(out)


def request_hashes(requests: Sequence[Mapping[str, Any]], arrivals: Sequence[float] | None) -> tuple[str, str]:
    """Hash ordered wire bodies without the host-local model path. Never publish the prompt bodies."""
    digest = hashlib.sha256()
    bodies = digest if arrivals is None else hashlib.sha256()
    if arrivals is not None:
        digest.update(json.dumps(arrivals, allow_nan=False).encode())
        digest.update(b"\n")
    for body in requests:
        normalized = {k: v for k, v in body.items() if k != "model"}
        line = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        digest.update(line)
        if arrivals is not None:
            bodies.update(line)
    return digest.hexdigest(), bodies.hexdigest()


def request_digest(requests: Sequence[Mapping[str, Any]], arrivals: Sequence[float] | None = None) -> str:
    return request_hashes(requests, arrivals)[0]


@dataclass(frozen=True, kw_only=True)
class Traffic:
    """Build one pass at a time. The same inputs apply to every engine and recording mode."""

    model: str
    vocabulary: int
    transform: Transform | None = None
    seed: int = 0
    response_mode: str = "full"
    prefix_policy: str = "shared"
    rate: float = 0
    timing_seed: int = 0

    def __post_init__(self) -> None:
        check_rate(self.rate)
        if self.vocabulary <= 0:
            raise ValueError("vocabulary must be positive")
        if self.response_mode not in RESPONSE_MODES or self.prefix_policy not in PREFIX_POLICIES:
            raise ValueError("invalid response mode or prefix policy")

    def validate_window(self, listed: Sequence[Workload], window: Window | None) -> None:
        if window is not None:
            for w in dict.fromkeys(listed):
                scheduled = w.schedule(self.model, self.vocabulary, self.seed, w.offered_rate or self.rate, self.timing_seed)
                window.check_arrivals([t for t, _ in scheduled.requests])

    def prepare(self, w: Workload, repeat: int, *, warmup: bool) -> tuple[list[dict], list[float] | None, dict[str, str]]:
        """Return wire bodies, scheduled offsets and the evidence safe to retain for this pass."""
        evidence: dict[str, str] = {}
        rate = w.offered_rate or self.rate
        scheduled = w.schedule(self.model, self.vocabulary, self.seed + int(warmup), rate, self.timing_seed)
        requests = [body for _, body in scheduled.requests]
        if w.prompt_profile != "original":
            if self.transform is None:
                raise ValueError(f"missing encoder for {w.prompt_profile}")
            for body in requests:
                prompt = self.transform(w.prompt_profile, body["prompt"])
                if len(prompt) != len(body["prompt"]) or any(not 0 <= n < self.vocabulary for n in prompt):
                    raise ValueError("prompt transformation changed length or exceeded the model vocabulary")
                body["prompt"] = prompt
        if self.response_mode == "stream":
            requests = [dict(body, stream=True, stream_options={"include_usage": True}) for body in requests]
        arrivals = [t for t, _ in scheduled.requests] if rate else None
        if not warmup:
            evidence["dataset"] = scheduled.identity
            if self.prefix_policy == "isolated" and not rate and W.SPELLED.fullmatch(w.dataset):
                # Compare the same synthetic request alone and under load, before per-pass salting.
                evidence["first_request_sha256"] = request_digest(requests[:1])
        key = "warmup" if warmup else "requests"
        if self.prefix_policy == "isolated":
            # Preserve tenant salts and arrival offsets before adding the repeat namespace.
            original, content = request_hashes(requests, arrivals)
            evidence[f"{key}_before_isolation_sha256"] = original
            if w.offered_rate is not None:
                evidence[f"{key}_content_sha256"] = content
            requests = isolate(requests, w.name, repeat, warmup=warmup)
        digest, bodies = request_hashes(requests, arrivals)
        evidence[f"{key}_sha256"] = digest
        evidence["warmup_bodies_sha256" if warmup else "bodies_sha256"] = bodies
        return requests, arrivals, evidence


    def preview(self, listed: Sequence[Workload], window: Window | None, *, warmup: bool) -> list[dict[str, Any]]:
        """Rehearse engine order and request fingerprints without retaining request bodies."""
        self.validate_window(listed, window)
        rows = []
        for engine, group in enumerate(engine_groups(listed).values()):
            for w, repeat in passes(group):
                bodies, arrivals, evidence = self.prepare(w, repeat, warmup=False)
                if warmup:
                    evidence.update(self.prepare(w, repeat, warmup=True)[2])
                rows.append(dict(engine=engine, name=w.name, repeat=repeat, requests=len(bodies),
                                 prompt_profile=w.prompt_profile,
                                 last_arrival_s=arrivals[-1] if arrivals else None, **evidence))
        return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, help="pinned tokenizer.json for readable profiles")
    parser.add_argument("--vocabulary", type=int, required=True)
    parser.add_argument("--workloads", default=WORKLOADS)
    parser.add_argument("--max-concurrency", type=int, help="limit client workers per workload")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True)
    request_arguments(parser)
    args = parser.parse_args()
    args.workloads = limit_concurrency(args.workloads, args.max_concurrency)
    rates = rate_plan(args.workloads, args.rates, args.rate)
    window = measurement_window(args.window, rates[0] if rates else args.rate, args.response_mode)
    # The host-local model path is excluded from the wire digest.
    traffic = Traffic(model="", vocabulary=args.vocabulary, seed=args.seed, response_mode=args.response_mode,
                      transform=encoder(args.prompt_profile, args.tokenizer),
                      prefix_policy=args.prefix_policy, rate=args.rate, timing_seed=args.timing_seed)
    rows = traffic.preview(workloads(args.workloads, args.rates, args.prompt_profile), window, warmup=args.warmup)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
