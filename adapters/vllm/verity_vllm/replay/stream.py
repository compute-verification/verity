"""The second engine's launch stream as a file, so alignment reruns with no engine: each step's observed launches
(signatures and storages, no tensor values) and the few arguments the replay read (`READ_LIMIT` bytes at most each,
compressed: the paged views' slots and tables and the emitted tokens), each once a step, one JSON object a line."""

from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

import numpy as np

from ..advice import Arrive, Boundary, Step
from ..errors import Refused
from ..kernels.kernel import Entry
from ..store import Layout
from .align import Observed, Storage
from .engine import SecondEngine
from .values import Moment

READ_LIMIT = 1 << 16
"""The most bytes of one read argument the stream holds, compressed; a larger one is noted as not held."""


def observed(o: Observed) -> dict[str, Any]:
    return {"symbol": o.symbol, "entry": o.entry.value, "constants": dict(o.constants), "warps": o.warps,
            "grid": list(o.grid), "arguments": {k: [s.allocation, s.offset, list(s.shape), list(s.strides), s.dtype]
                                                for k, s in o.arguments.items()}, "outside": o.outside}


def unobserved(d: Mapping[str, Any]) -> Observed:
    return Observed(symbol=d["symbol"], entry=Entry(d["entry"]), constants=d["constants"], warps=d["warps"],
                    grid=tuple(d["grid"]), arguments={k: Storage(allocation=a, offset=o, shape=tuple(sh),
                                                                 strides=tuple(st), dtype=dt)
                                                      for k, (a, o, sh, st, dt) in d["arguments"].items()},
                    outside=d.get("outside", False))


def _plain(value: Any) -> Any:
    """A numpy or torch scalar a launch's constants or grid hold, as the Python value it equals."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} in a launch's signature is not a scalar")


def refused(record: Mapping[str, Any]) -> Refused:
    """The refusal ``record`` holds, as the replay raised it: launch-diverged and values-unavailable as they were, any
    other as values-unavailable naming it."""
    reason, detail = record["refused"]
    if reason == "launch-diverged":
        return Refused("launch-diverged", detail)
    return Refused("values-unavailable", detail if reason == "values-unavailable" else f"{reason}: {detail}")


class Recording:
    """``engine``, each step's launches and each argument read from it written to ``out`` as they happen."""

    def __init__(self, engine: SecondEngine, out: IO[str]) -> None:
        self._engine, self._out = engine, out
        self._read: set[tuple[int, int, str, bool]] = set()

    def _write(self, record: Mapping[str, Any]) -> None:
        self._out.write(json.dumps(record, sort_keys=True, default=_plain) + "\n")
        self._out.flush()

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        self._write({"restore": boundary.boundary})
        self._engine.restore(layout, boundary, waiting)

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        try:
            seen = self._engine.step(step, joining, finished, keep)
        except Refused as e:
            self._write({"step": step.step, "refused": [e.reason, e.detail]})
            raise
        self._write({"step": step.step, "launches": [[observed(o) for o in rank] for rank in seen]})
        self._read = set()
        return seen

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        at = [rank, launch, argument, end]
        written = (rank, launch, argument, end) in self._read
        self._read.add((rank, launch, argument, end))
        try:
            value = np.ascontiguousarray(self._engine.read(rank, launch, argument, end))
        except Refused as e:
            if not written:
                self._write({"read": at, "refused": [e.reason, e.detail]})
            raise
        if written:
            return value
        packed = zlib.compress(value.tobytes())
        if len(packed) > READ_LIMIT:
            self._write({"read": at, "refused": ["values-unavailable", f"{value.nbytes} bytes, {len(packed)} compressed, "
                                                                       "more than the stream holds of one value"]})
        else:
            self._write({"read": at, "dtype": value.dtype.str, "shape": list(value.shape), "zlib": True,
                         "data": base64.b64encode(packed).decode()})
        return value

    def close(self) -> None:
        self._engine.close()


class Replayed:
    """A second engine that answers from a launch stream ``path`` in its order: each step's launches as observed and
    each read as made. Refused ``launch-diverged`` for a step the stream holds elsewhere, ``values-unavailable`` for a
    read it does not hold."""

    def __init__(self, path: Path) -> None:
        self._records = [json.loads(line) for line in path.read_text().splitlines() if line]
        self._at = 0
        self._reads: dict[tuple[int, int, str, bool], dict[str, Any]] = {}

    def _take(self, kind: str) -> dict[str, Any] | None:
        """The next record if it is of ``kind``, else None; a step's reads, which follow it, become `_reads`."""
        if self._at == len(self._records) or kind not in self._records[self._at]:
            return None
        record = self._records[self._at]
        self._at += 1
        self._reads = {}
        while self._at < len(self._records) and "read" in self._records[self._at]:
            self._reads[tuple(self._records[self._at]["read"])] = self._records[self._at]
            self._at += 1
        return record

    def _here(self) -> str:
        return "nothing" if self._at == len(self._records) else json.dumps(self._records[self._at])[:200]

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        here = self._here()
        record = self._take("restore")
        if record is None or record["restore"] != boundary.boundary:
            raise Refused("launch-diverged", f"boundary {boundary.boundary}: the stream holds {here} here")

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        here = self._here()
        record = self._take("step")
        if record is None or record["step"] != step.step:
            raise Refused("launch-diverged", f"step {step.step}: the stream holds {here} here")
        if "refused" in record:
            raise refused(record)
        return tuple(tuple(unobserved(o) for o in rank) for rank in record["launches"])

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        record = self._reads.get((rank, launch, argument, end))
        if record is None:
            raise Refused("values-unavailable", f"rank {rank}: argument {argument} of launch {launch} is not in the stream")
        if "refused" in record:
            raise refused(record)
        data = base64.b64decode(record["data"])
        return np.frombuffer(zlib.decompress(data) if record.get("zlib") else data,
                             np.dtype(record["dtype"])).reshape(record["shape"])

    def close(self) -> None:
        pass
