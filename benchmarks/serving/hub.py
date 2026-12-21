"""Fetch and verify a pinned Hub snapshot, or verify an existing snapshot offline."""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import Any


def check_shard(path: Path, digest: str) -> str | None:
    if not path.is_file():
        return path.name
    with path.open("rb") as f:
        return None if hashlib.file_digest(f, "sha256").hexdigest() == digest else path.name


def check_config(directory: Path, digest: str) -> None:
    path = directory / "config.json"
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("config.json differs from the checkpoint pin")


def transfer(directory: Path, want: Mapping[str, Any]) -> Callable[[str], None]:
    """Fetch metadata first. Keep the optional Hub dependency off the offline path."""
    from huggingface_hub import hf_hub_download, snapshot_download

    repo, revision = want["repo"], want["revision"]
    snapshot_download(repo, revision=revision, local_dir=directory,
                      allow_patterns=["*.json", "*.txt", "*.model", "*.py", "*.jinja"])

    def download(name: str) -> None:
        hf_hub_download(repo, filename=name, revision=revision, local_dir=directory)

    return download


def stage(directory: Path, want: Mapping[str, Any], *, present: bool) -> None:
    """Overlap downloads and verification. After a failure, drain only work already in flight."""
    start = time.monotonic()
    shards = want["safetensors_sha256"]
    if not shards:
        raise ValueError("empty checkpoint manifest")
    download = None if present else transfer(directory, want)
    check_config(directory, want["config_sha256"])
    if present:
        missing = sorted(name for name in shards if not (directory / name).is_file())
        if missing:
            raise ValueError(f"shards not the pin's: {missing}")
    slots = BoundedSemaphore(8)
    stopped = Event()

    def checked(name: str) -> tuple[float, str | None]:
        try:
            if stopped.is_set():
                return start, None
            if download is not None:
                with slots:
                    if stopped.is_set():
                        return start, None
                    download(name)
            fetched = time.monotonic() if download is not None else start
            bad = check_shard(directory / name, shards[name])
            if bad is not None:
                stopped.set()
            return fetched, bad
        except Exception:
            stopped.set()
            raise

    with ThreadPoolExecutor(16) as workers:
        try:
            results = list(workers.map(checked, shards))
        except BaseException:
            # A phase timeout can interrupt the coordinator while downloads are queued.
            stopped.set()
            raise
    bad = sorted(name for _, name in results if name is not None)
    if bad or stopped.is_set():
        raise ValueError(f"shards not the pin's: {bad}")
    check_config(directory, want["config_sha256"])
    fetched = max(t for t, _ in results)
    end = time.monotonic()
    print(f"{directory}: verified {len(shards)} shards in {end - start:.1f} s "
          f"(fetch {fetched - start:.1f} s, remaining checks {end - fetched:.1f} s)")
