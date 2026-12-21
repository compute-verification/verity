"""Opt-in filesystem space sampling in the session parent, outside the inference processes."""
from __future__ import annotations

import contextlib
import os
import shutil
import stat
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


@dataclass
class DirectoryUsage:
    """Allocated file blocks under this session's own directory, deduplicated by inode."""

    samples: int = 0
    errors: int = 0
    peak_allocated_bytes: int | None = None

    def sample(self, root: Path) -> None:
        seen = set()
        total = 0

        def failed(exc: OSError) -> None:
            raise exc

        try:
            for _, _, names, fd in os.fwalk(root, onerror=failed):
                for name in names:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    key = info.st_dev, info.st_ino
                    if stat.S_ISREG(info.st_mode) and key not in seen:
                        seen.add(key)
                        total += info.st_blocks * 512
        except OSError:
            self.errors += 1
            return
        self.samples += 1
        self.peak_allocated_bytes = max(self.peak_allocated_bytes or 0, total)


@contextlib.contextmanager
def monitor(out: Path, scratch: Path, *, interval: float = 5.0, stage: Path | None = None) -> Iterator[dict[str, str]]:
    """Sample mount totals and private files separately. Short-lived peaks can be missed."""
    from verity_vllm.recorder import placement

    if interval <= 0:
        raise ValueError("expected a positive storage sampling interval")
    workers = scratch / "placement"
    diagnostics = {}
    try:
        workers.mkdir(mode=0o700)
    except OSError:
        print("Worker placement unavailable", file=sys.stderr)
    else:
        diagnostics[placement.DIRECTORY] = str(workers)
    private = {"scratch": scratch}
    if stage is not None:
        private["checkpoint"] = stage
    usage = {name: DirectoryUsage() for name in private}
    paths = {"scratch": scratch, "shm": Path("/dev/shm"), "output": out}
    spaces = {name: Space() for name in paths}
    stop = threading.Event()

    def sample() -> None:
        for name, path in paths.items():
            spaces[name].sample(path)
        for name, path in private.items():
            usage[name].sample(path)

    def watch() -> None:
        while not stop.wait(interval):
            sample()

    sample()
    thread = threading.Thread(target=watch, name="storage", daemon=True)
    thread.start()
    try:
        yield diagnostics
    finally:
        stop.set()
        thread.join()
        sample()
        try:
            write_json(out / "storage.json", {"scope": "sampled filesystem and session usage", "interval_s": interval,
                                              "workers": placement.observations(workers) if diagnostics else [],
                                              "private_directories": {k: asdict(v) for k, v in usage.items()},
                                              "mounts": {name: asdict(s) for name, s in spaces.items()},
                                              "scratch_shares_shm": same_device(scratch, paths["shm"])})
        except OSError:
            print("Could not publish storage measurements", file=sys.stderr)


def same_device(left: Path, right: Path) -> bool | None:
    try:
        return left.stat().st_dev == right.stat().st_dev
    except OSError:
        print("Unable to compare scratch and shared memory devices", file=sys.stderr)
        return None
