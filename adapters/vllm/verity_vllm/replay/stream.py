"""The second engine's launch stream as a file, so alignment reruns with no engine: each step's observed launches
(signatures and storages, no tensor values) and the arguments retained for alignment or read during replay (`READ_LIMIT` bytes at most each,
compressed: the paged views' slots and tables and the emitted tokens), each once a step, one JSON object a line."""

from __future__ import annotations

import base64
import gzip
import json
import zlib
from collections.abc import Collection, Generator, Mapping, Sequence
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
                    outside=d["outside"])


def _plain(value: Any) -> Any:
    """A numpy or torch scalar a launch's constants or grid hold, as the Python value it equals."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"{type(value).__name__} in a launch's signature is not a scalar")


def _refusal(record: Mapping[str, Any]) -> Refused:
    """The refusal ``record`` holds, as the engine raised it: its reason is read here, not spelled, and `Refused`
    holds it to its list."""
    rebuild, (reason, detail) = Refused, record["refused"]
    return rebuild(reason, detail)


class Recorded:
    """``engine``, each step's launches and each argument read from it written to ``out`` as they happen.

    With ``capture_kept``, also archive alignment inputs that an early refusal would leave unread. Call
    `finish_capture` before materializing applications so their additional tensors stay demand-driven.
    """

    def __init__(self, engine: SecondEngine, out: IO[str], *, capture_kept: bool = False) -> None:
        self._engine, self._out = engine, out
        self._capture_kept = capture_kept
        self.first_missing: tuple[str, str] | None = None
        self._pending: Sequence[Collection[Moment]] = ()
        self._read: set[tuple[int, int, str, bool]] = set()

    def _drain(self) -> None:
        for rank, moments in enumerate(self._pending):
            for launch, argument, end in sorted(moments):
                if (rank, launch, argument, end) not in self._read:
                    try:
                        self.read(rank, launch, argument, end)
                    except Refused:
                        pass  # read wrote the refusal. It must not replace the original divergence.
        self._pending = ()

    def finish_capture(self) -> None:
        """Flush the last step's remaining alignment inputs and return to recording only actual reads."""
        self._drain()
        self._capture_kept = False

    def _write(self, record: Mapping[str, Any]) -> None:
        if "read" in record and "refused" in record and self.first_missing is None:
            reason, detail = record["refused"]
            self.first_missing = reason, f"read {record['read']}: {detail}"
        self._out.write(json.dumps(record, sort_keys=True, default=_plain) + "\n")
        self._out.flush()

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        self._drain()
        self._write({"restore": boundary.boundary})
        self._engine.restore(layout, boundary, waiting)

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        self._drain()
        try:
            seen = self._engine.step(step, joining, finished, keep)
        except Refused as e:
            self._write({"step": step.step, "refused": [e.reason, e.detail]})
            raise
        self._write({"step": step.step, "launches": [[observed(o) for o in rank] for rank in seen]})
        self._read = set()
        if self._capture_kept:
            self._pending = keep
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
            self._write({"read": at, "dtype": value.dtype.str, "shape": list(value.shape),
                         "data": base64.b64encode(packed).decode()})
        return value

    def close(self) -> None:
        self.finish_capture()
        self._engine.close()


def _records(path: Path) -> Generator[dict[str, Any] | bytes, None, None]:
    with gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb") as stream:
        for line in stream:
            if not line.isspace():
                # Recorded sorts keys. Keep its large launch event encoded until the
                # consumer asks for that step. Other key orders still parse normally.
                yield line if line.startswith(b'{"launches":') else json.loads(line)


class Replayed:
    """A second engine that answers from a launch stream ``path`` in its order: each step's launches as observed and
    each read as made. Refused ``launch-diverged`` for a step the stream holds elsewhere, ``values-unavailable`` for a
    read it does not hold, and as the engine was for a step or a read the stream holds refused."""

    def __init__(self, path: Path) -> None:
        self._records = _records(path)
        self._next = next(self._records, None)
        self._reads: dict[tuple[int, int, str, bool], dict[str, Any]] = {}

    def _take(self, kind: str, index: int) -> dict[str, Any]:
        """Consume one event and its reads, keeping only one event of lookahead."""
        record = json.loads(self._next) if isinstance(self._next, bytes) else self._next
        if not isinstance(record, dict) or type(record.get(kind)) is not int or record[kind] != index:
            here = "nothing" if record is None else "a different event"
            label = "boundary" if kind == "restore" else kind
            raise Refused("launch-diverged", f"{label} {index}: the stream holds {here} here")
        self._reads.clear()
        self._next = next(self._records, None)
        while isinstance(self._next, dict) and "read" in self._next:
            key = self._next["read"]
            if (not isinstance(key, list) or len(key) != 4 or type(key[0]) is not int or key[0] < 0
                    or type(key[1]) is not int or key[1] < 0 or not isinstance(key[2], str)
                    or type(key[3]) is not bool or "step" in self._next or "restore" in self._next):
                raise Refused("launch-diverged", f"{kind} {index}: invalid read position")
            position = key[0], key[1], key[2], key[3]
            if position in self._reads:
                raise Refused("launch-diverged", f"{kind} {index}: repeated read position")
            self._reads[position] = self._next
            self._next = next(self._records, None)
        return record

    def restore(self, layout: Layout, boundary: Boundary, waiting: Sequence[Arrive]) -> None:
        self._take("restore", boundary.boundary)

    def step(self, step: Step, joining: Sequence[Arrive], finished: Collection[int],
             keep: Sequence[Collection[Moment]]) -> tuple[tuple[Observed, ...], ...]:
        record = self._take("step", step.step)
        if "refused" in record:
            raise _refusal(record)
        return tuple(tuple(unobserved(o) for o in rank) for rank in record["launches"])

    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        record = self._reads.get((rank, launch, argument, end))
        if record is None:
            raise Refused("values-unavailable", f"rank {rank}: argument {argument} of launch {launch} is not in the stream")
        if "refused" in record:
            raise _refusal(record)
        data = zlib.decompress(base64.b64decode(record["data"]))
        return np.frombuffer(data, np.dtype(record["dtype"])).reshape(record["shape"])

    def close(self) -> None:
        self._records.close()
        self._next = None
        self._reads.clear()
