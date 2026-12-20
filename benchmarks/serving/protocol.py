"""The serving experiment shared by the node session and the interleaved benchmark."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path


RESPONSE_MODES = ("full", "stream")
PREFIX_POLICIES = ("shared", "isolated")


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
    rate: float = 0.0
    timing_seed: int = 0
    startup_s: float = 3600.0
    advice_bits: int = 1 << 32

    def __post_init__(self) -> None:
        check_rate(self.rate)
        if self.response_mode not in RESPONSE_MODES:
            raise ValueError("invalid response mode")

    def command(self, phase: str, out: Path, *, stock: Path | None = None, store: Path | None = None) -> list[str]:
        """Arguments for the phase CLI. Only plain uses stock's kernel and only record writes the store."""
        args = [phase, "--configuration", self.configuration, "--checkpoint", str(self.checkpoint),
                "--workloads", self.workloads, "--seed", str(self.seed), "--warmup" if self.warmup else "--no-warmup",
                "--prefix-policy", self.prefix_policy, "--startup-s", str(self.startup_s),
                "--response-mode", self.response_mode, "--rate", str(self.rate), "--timing-seed", str(self.timing_seed),
                "--advice-bits", str(self.advice_bits), "--out", str(out)]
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
