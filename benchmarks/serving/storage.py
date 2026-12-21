"""Opt-in filesystem space sampling in the session parent, outside the inference processes."""
from __future__ import annotations

import contextlib
import shutil
import sys
import threading
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmarks.serving.artifacts import write_json


@dataclass
class Space:
    samples: int = 0
    errors: int = 0
    total_bytes: int | None = None
    initial_available_bytes: int | None = None
    minimum_available_bytes: int | None = None
    peak_used_bytes: int | None = None
    peak_available_drop_bytes: int | None = None

    def sample(self, path: Path) -> None:
        try:
            total, used, free = shutil.disk_usage(path)
        except OSError:
            self.errors += 1
            return
        if self.initial_available_bytes is None:
            self.total_bytes = total
            self.initial_available_bytes = free
        self.samples += 1
        self.minimum_available_bytes = free if self.minimum_available_bytes is None else min(self.minimum_available_bytes, free)
        self.peak_used_bytes = max(self.peak_used_bytes or 0, used)
        self.peak_available_drop_bytes = self.initial_available_bytes - self.minimum_available_bytes


@contextlib.contextmanager
def monitor(out: Path, scratch: Path, *, interval: float = 5.0) -> Iterator[None]:
    """Sample mount totals only. Other users and allocations between samples affect interpretation."""
    if interval <= 0:
        raise ValueError("expected a positive storage sampling interval")
    paths = {"scratch": scratch, "shm": Path("/dev/shm"), "output": out}
    spaces = {name: Space() for name in paths}
    stop = threading.Event()

    def sample() -> None:
        for name, path in paths.items():
            spaces[name].sample(path)

    def watch() -> None:
        while not stop.wait(interval):
            sample()

    sample()
    thread = threading.Thread(target=watch, name="storage", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        sample()
        try:
            write_json(out / "storage.json", {"scope": "sampled filesystem totals", "interval_s": interval,
                                              "mounts": {name: asdict(s) for name, s in spaces.items()},
                                              "scratch_shares_shm": same_device(scratch, paths["shm"])})
        except OSError:
            print("Could not publish storage measurements", file=sys.stderr)


def same_device(left: Path, right: Path) -> bool | None:
    try:
        return left.stat().st_dev == right.stat().st_dev
    except OSError:
        return None
