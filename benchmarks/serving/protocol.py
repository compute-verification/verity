"""The serving experiment shared by the node session and the interleaved benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from benchmarks.serving.baseline import SCHEDULERS
from benchmarks.serving.telemetry import DIAGNOSTICS
from benchmarks.serving.prompts import profile_plan


RESPONSE_MODES = ("full", "stream")
PREFIX_POLICIES = ("shared", "isolated")


def traffic_arguments(parser: argparse.ArgumentParser) -> None:
    """The same load contract for a session and each of its independent serving phases."""
    parser.add_argument("--server-metrics", choices=tuple(DIAGNOSTICS), default="off",
                        help="request vLLM prompt cache and engine timing details in every arm")
    parser.add_argument("--stock-scheduler", choices=SCHEDULERS, default="matched",
                        help="default leaves stock sequence and batched-token limits to vLLM")
    request_arguments(parser)


def request_arguments(parser: argparse.ArgumentParser) -> None:
    """Input controls shared with the offline rehearsal, independent of server settings."""
    parser.add_argument("--prompt-profile", default="original", help="one profile or a comma-separated plan")
    parser.add_argument("--prefix-policy", choices=PREFIX_POLICIES, default="shared",
                        help="isolated gives warmup and each measured pass separate prefix-cache namespaces")
    parser.add_argument("--response-mode", choices=RESPONSE_MODES, default="full")
    parser.add_argument("--rate", type=float, default=0.0, help="offered requests/s, zero for unpaced")
    parser.add_argument("--rates", default="", help="one positive rate per listed workload, in order")
    parser.add_argument("--timing-seed", type=int, default=0)
    parser.add_argument("--window", default="", help="START:END seconds within scheduled streaming traffic")


@dataclass(frozen=True)
class Window:
    """Half-open measurement interval, relative to the pass until shifted to the client clock."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if not 0 <= self.start < self.end < math.inf:
            raise ValueError("window needs finite seconds with 0 <= START < END")

    def contains(self, t: float) -> bool:
        return self.start <= t < self.end

    def check_arrivals(self, arrivals: Sequence[float]) -> None:
        if not arrivals or arrivals[-1] < self.end or not any(map(self.contains, arrivals)):
            raise ValueError("measurement window needs arrivals inside and through its end")

    def shifted(self, origin: float) -> Window:
        return Window(origin + self.start, origin + self.end)


def rate_plan(workloads: str, rates: str, rate: float = 0.0) -> tuple[float, ...]:
    """Assign rates to existing passes without changing the requested work or order."""
    check_rate(rate)
    if not rates:
        return ()
    if rate:
        raise ValueError("use either --rates or --rate")
    values = tuple(map(float, rates.split(",")))
    if len(values) != len(workloads.split(",")) or not all(0 < r < math.inf for r in values):
        raise ValueError("--rates needs one finite positive rate per workload")
    return values


def measurement_window(text: str, rate: float, mode: str) -> Window | None:
    check_rate(rate)
    if mode not in RESPONSE_MODES:
        raise ValueError("invalid response mode")
    if not text:
        return None
    if not rate or mode != "stream":
        raise ValueError("--window needs --response-mode stream and a positive --rate")
    try:
        start, end = map(float, text.split(":"))
    except ValueError as e:
        raise ValueError("--window needs START:END in seconds") from e
    return Window(start, end)


def isolate(requests: list[dict], workload: str, repeat: int, *, warmup: bool) -> list[dict]:
    """Separate cache namespaces across passes, retaining prefix sharing within each pass.

    The namespace follows the workload and occurrence, independent of the arm,
    physical engine and scheduling order. Preserve any existing tenant partition.
    """
    def salt(body: dict) -> str:
        key = [workload, repeat, warmup, body.get("cache_salt")]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()

    return [dict(body, cache_salt=salt(body)) for body in requests]


@dataclass(frozen=True, kw_only=True)
class ServingTrial:
    """Workloads in order on one engine. The driver owns process lifetime and the order across arms."""

    configuration: str
    checkpoint: Path
    workloads: str
    seed: int = 0
    warmup: bool = True
    response_mode: str = "full"
    prefix_policy: str = "shared"
    prompt_profile: str = "original"
    stock_scheduler: str = "matched"
    server_metrics: str = "off"
    window: str = ""
    rate: float = 0.0
    rates: str = ""
    timing_seed: int = 0
    startup_s: float = 3600.0
    advice_bits: int = 1 << 32

    def __post_init__(self) -> None:
        if self.stock_scheduler not in SCHEDULERS:
            raise ValueError(f"unknown stock scheduler policy {self.stock_scheduler!r}")
        profile_plan(self.prompt_profile, len(self.workloads.split(",")))
        rates = rate_plan(self.workloads, self.rates, self.rate)
        measurement_window(self.window, rates[0] if rates else self.rate, self.response_mode)

    def command(self, phase: str, out: Path, *, stock: Path | None = None, store: Path | None = None) -> list[str]:
        """Arguments for the phase CLI. Only plain uses stock's kernel and only record writes the store."""
        args = [phase, "--configuration", self.configuration, "--checkpoint", str(self.checkpoint),
                "--workloads", self.workloads, "--seed", str(self.seed), "--warmup" if self.warmup else "--no-warmup",
                "--stock-scheduler", self.stock_scheduler, "--server-metrics", self.server_metrics,
                "--prompt-profile", self.prompt_profile,
                "--prefix-policy", self.prefix_policy, "--startup-s", str(self.startup_s),
                "--response-mode", self.response_mode, "--rate", str(self.rate), "--timing-seed", str(self.timing_seed),
                "--advice-bits", str(self.advice_bits), "--out", str(out)]
        if self.rates:
            args.extend(["--rates", self.rates])
        if self.window:
            args.extend(["--window", self.window])
        if phase == "record":
            if store is None:
                raise ValueError("record needs a store")
            args.extend(["--store", str(store)])
        elif phase == "plain":
            if stock is not None:
                args.extend(["--stock-topk", str(stock)])
        elif phase != "settings":
            raise ValueError(f"unknown serving phase {phase!r}")
        return args


def check_rate(rate: float) -> None:
    """Zero selects the existing unpaced client."""
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("--rate needs a finite nonnegative requests per second")
