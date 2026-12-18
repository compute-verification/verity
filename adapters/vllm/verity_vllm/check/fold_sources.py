"""A capture's snapshots (`SnapshotStore`): the views a capture dumped and their element words.  Torch-free."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm.observe.events import ViewDesc

_NP = {"bfloat16": np.uint16, "float16": np.uint16, "float32": np.uint32, "int32": np.uint32, "uint32": np.uint32,
       "int64": np.uint64, "uint64": np.uint64, "float64": np.uint64, "int8": np.uint8, "uint8": np.uint8, "bool": np.uint8, "int16": np.uint16}


def _load_json(path: Path) -> Any:
    with open(path) as f:
        return json.load(f)


# --- snapshots --------------------------------------------------------------------------------------------

@dataclass
class Snapshot:
    event: int
    arg: str
    view: ViewDesc
    file: Path
    sha256: str | None = None
    step: int | None = None
    spanned: bool = True          # L1's layout: raw bytes of the storage span the view covers (else logical row-major)
    lo: int = 0                   # first storage element of the file (spanned layout)
    _words: np.ndarray | None = field(default=None, repr=False)
    _index: dict[int, int] | None = field(default=None, repr=False)   # storage element -> logical position (logical layout)

    def contiguous(self) -> bool:
        exp = 1
        for n, s in zip(reversed(self.view.shape), reversed(self.view.strides)):
            if n != 1 and s != exp:
                return False
            exp *= n
        return True


class SnapshotStore:
    """The `snapshots.json` index of one capture (`verity-capture/snapshots/v1`: `entries` with event, path, view,
    byte_offset/nbytes of the spanned storage bytes, file, step) and the element words of its files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        idx = self.root / "snapshots.json"
        if not idx.exists():
            raise FileNotFoundError(idx)
        raw = _load_json(idx)
        self.meta = {k: v for k, v in raw.items() if k != "entries"} if isinstance(raw, dict) else {}
        entries: Any = raw.get("entries", raw.get("snapshots", raw)) if isinstance(raw, dict) else raw
        if isinstance(entries, dict):   # {event_id: [entry...]} or {event_id: {arg: entry}}
            flat = []
            for k, v in entries.items():
                items = v.values() if isinstance(v, dict) and not ("view" in v or "$v" in v) else (v if isinstance(v, list) else [v])
                for e in items:
                    e = dict(e)
                    e.setdefault("event", int(k))
                    flat.append(e)
            entries = flat
        default_layout = self.meta.get("layout", "spanned-storage-bytes")
        # `skipped` entries (a tensor of more bytes than the capture's `snapshot_max_bytes_op`, D87) describe a view that was
        # NOT dumped: no `file`.  They must not become Snapshots (the empty file path resolved to the capture root and
        # `_raw` raised IsADirectoryError the first time a boundary value lived in a skipped alloc — OLMoE B8-static's
        # 1300-token step 0); they are kept aside for the report.
        self.skipped: list[dict] = [e for e in entries if isinstance(e, dict) and e.get("skipped")]
        self._file([self._entry(e, default_layout) for e in entries if not (isinstance(e, dict) and e.get("skipped"))])

    def _file(self, entries: list[Snapshot]) -> None:
        """Hold ``entries``, by event and by allocation in event order."""
        self.entries = entries
        self.by_event: dict[int, list[Snapshot]] = defaultdict(list)
        self.by_alloc: dict[int, list[Snapshot]] = defaultdict(list)
        for s in self.entries:
            self.by_event[s.event].append(s)
            self.by_alloc[s.view.alloc].append(s)
        for lst in self.by_alloc.values():
            lst.sort(key=lambda s: s.event)
        self.steps = sorted({s.step for s in self.entries if s.step is not None})

    def _entry(self, e: dict, default_layout: str) -> Snapshot:
        ev: Any = e.get("event", e.get("event_id", e.get("id")))
        arg = e.get("arg", e.get("arg_path", e.get("path", "")))
        v = e.get("view", e)
        view = ViewDesc.from_json(v) if isinstance(v, dict) and "$v" in v else ViewDesc.from_json({"$v": v}) if isinstance(v, list) else ViewDesc(**v)
        f = Path(e.get("file", e.get("path_file", "")))
        if not f.is_absolute():
            f = self.root / f
        layout = e.get("layout", default_layout)
        spanned = layout == "spanned-storage-bytes"
        lo = _extent(view)[0]
        if spanned and "byte_offset" in e:
            lo = int(e["byte_offset"]) // view.itemsize
        return Snapshot(int(ev), str(arg), view, f, e.get("sha256"), e.get("step"), spanned, lo)

    def _raw(self, s: Snapshot) -> np.ndarray:
        """The file's words: storage order from element `s.lo` (spanned layout) or logical row-major order."""
        if s._words is None:
            raw = np.fromfile(s.file, dtype=np.uint8)
            dt = _NP[s.view.dtype]
            isz = s.view.itemsize
            lo, hi = _extent(s.view)
            if s.spanned:
                if raw.size < (hi - s.lo) * isz or s.lo > lo:
                    raise ValueError(f"snapshot {s.file}: {raw.size} bytes from element {s.lo} do not span {s.view!r}")
            elif raw.size != s.view.numel * isz:
                raise ValueError(f"snapshot {s.file}: {raw.size} bytes for {s.view!r} ({s.view.numel} elements)")
            s._words = raw.view(dt).reshape(-1)
        return s._words

    def words(self, s: Snapshot) -> np.ndarray:
        """Element words of the snapshot in row-major logical order of its view."""
        return self.extract(s, s.view)

    def covers(self, s: Snapshot, view: ViewDesc) -> bool:
        if view.alloc != s.view.alloc or view.numel == 0:
            return False
        lo, hi = _extent(view)
        slo, shi = _extent(s.view)
        if view.itemsize != s.view.itemsize:   # a spanned dump's bytes read at another element width
            vi, si = view.itemsize, s.view.itemsize
            return s.spanned and lo * vi >= min(slo, s.lo) * si and hi * vi <= shi * si
        if s.spanned:   # every byte of the span was dumped
            return lo >= min(slo, s.lo) and hi <= shi
        if lo < slo or hi > shi:
            return False
        if s.contiguous():
            return True
        idx = self._index(s)
        return all(int(e) in idx for e in _storage_indices(view).reshape(-1))

    def _index(self, s: Snapshot) -> dict[int, int]:
        if s._index is None:
            s._index = {int(e): i for i, e in enumerate(_storage_indices(s.view).reshape(-1))}
        return s._index

    def extract(self, s: Snapshot, view: ViewDesc) -> np.ndarray:
        """Words of `view` (inside `s`, same element width), in row-major order of `view`."""
        w = self._raw(s)
        el = _storage_indices(view).reshape(-1)
        if view.itemsize != s.view.itemsize:
            if not s.spanned:
                raise ValueError(f"{view!r} reads {s.view!r}'s dump at another element width, which only a spanned dump allows")
            vi = view.itemsize
            at = (el * vi - s.lo * s.view.itemsize)[:, None] + np.arange(vi)
            return w.view(np.uint8)[at].reshape(-1).view(_NP[view.dtype])
        if s.spanned:
            return w[el - s.lo]
        if s.contiguous():
            return w[el - s.view.offset]
        idx = self._index(s)
        return w[np.fromiter((idx[int(e)] for e in el), dtype=np.int64, count=el.size)]

    def find(self, view: ViewDesc, *, at: int | None = None, before: int | None = None) -> Snapshot | None:
        """The snapshot covering `view`: of event `at`, or the latest with event id < `before`."""
        cands = self.by_event.get(at, []) if at is not None else self.by_alloc.get(view.alloc, [])
        best = None
        for s in cands:   # by_alloc lists are sorted by event id
            if before is not None and s.event >= before:
                if at is None:
                    break
                continue
            if self.covers(s, view):
                best = s
                if at is not None:
                    break
        return best


def _storage_indices(v: ViewDesc) -> np.ndarray:
    idx = np.array(v.offset, dtype=np.int64)
    for n, s in zip(v.shape, v.strides):
        idx = np.add.outer(idx, np.arange(n, dtype=np.int64) * s)
    return idx.reshape(v.shape) if v.shape else idx.reshape(())


def _extent(v: ViewDesc) -> tuple[int, int]:
    lo = hi = v.offset
    for n, s in zip(v.shape, v.strides):
        if n > 1:
            if s >= 0:
                hi += (n - 1) * s
            else:
                lo += (n - 1) * s
    return lo, hi + 1
