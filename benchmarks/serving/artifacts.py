"""Atomic publication of phase files and the public subset of a recorder store."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def _staged(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """Replace the previous result only after serialization succeeds."""
    with _staged(path) as tmp:
        tmp.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def _directory(path: Path) -> bool:
    return not path.is_symlink() and path.is_dir()


def _candidates(store: Path) -> Iterator[Path]:
    """Descend only into the public layout. Never enumerate KV state or prompts."""
    for epoch in store.iterdir():
        if not epoch.name.isdecimal() or not _directory(epoch):
            continue
        yield epoch / "advice"
        yield epoch / "stop"
        if _directory(epoch / "boundaries") and _directory(epoch / "boundaries/0"):
            yield epoch / "boundaries/0/index.json"
        emitted = epoch / "emitted"
        if _directory(emitted):
            yield from (p for p in emitted.iterdir() if p.name.isdecimal())
    launches = store / "launches"
    if _directory(launches):
        yield from (p for p in launches.iterdir() if p.suffix == ".jsonl" and p.stem.isdecimal())
    for phase in ("config", "close", "replay", "record"):
        yield store / f"{phase}.json"


def _stamp(path: Path) -> tuple[int, ...]:
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Publisher:
    """Reuse intact copies within one recording session. A fresh session trusts no prior files."""

    def __init__(self, store: Path, out: Path) -> None:
        if store.resolve() == out.resolve():
            raise ValueError("published output must be separate from the recorder store")
        self.store = store
        self.out = out
        self._copies: dict[Path, tuple[tuple[int, ...], tuple[int, ...]]] = {}

    def publish(self) -> None:
        for source in _candidates(self.store):
            if source.is_symlink() or not source.is_file():
                continue
            target = self.out / source.relative_to(self.store)
            before = _stamp(source)
            previous = self._copies.get(source)
            if previous and previous[0] == before and target.exists() and previous[1] == _stamp(target):
                continue
            with _staged(target) as tmp:
                shutil.copyfile(source, tmp)
            # A live epoch may grow during the copy. Its next save must refresh it.
            self._copies[source] = before, _stamp(target)


def posted(store: Path, out: Path) -> None:
    """Publish a standalone snapshot for offline close and alignment."""
    Publisher(store, out).publish()
