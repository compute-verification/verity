"""The serving experiment shared by the node session and the interleaved benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class ServingTrial:
    """Workloads in order on one engine. The driver owns process lifetime and the order across arms."""

    configuration: str
    checkpoint: Path
    workloads: str
    seed: int = 0
    warmup: bool = True
    startup_s: float = 3600.0
    advice_bits: int = 1 << 32

    def command(self, phase: str, out: Path, *, stock: Path | None = None, store: Path | None = None) -> list[str]:
        """Arguments for the phase CLI. Only plain uses stock's kernel and only record writes the store."""
        args = [phase, "--configuration", self.configuration, "--checkpoint", str(self.checkpoint),
                "--workloads", self.workloads, "--seed", str(self.seed), "--warmup" if self.warmup else "--no-warmup",
                "--startup-s", str(self.startup_s), "--advice-bits", str(self.advice_bits), "--out", str(out)]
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
