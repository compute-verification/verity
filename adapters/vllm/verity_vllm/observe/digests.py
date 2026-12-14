"""A capture's digests (`ObserverConfig.digest_dir`): of every step it observes, logged or not (or of `digest_steps`
alone), the SHA-512 of each value the step's calls produce, in the order they produce them: the tensors an aten call
returns, unless it returns a view of what it was given or memory it did not write (``empty``); every tensor another
call (a custom op, a Python entry point, a Triton launch) is handed or returns, which it may have written. Each is
copied as a snapshot is and hashed at the step's end, and nothing of it is kept but the digest: ``digests.bin`` holds
a record a value (`DIGEST`: the call's id, the tensor's path there, the bytes its view spans and their digest; a
weight or buffer has none, and one over the limit or not readable on the host is listed without one), and
``digests.json`` each step's place in it, with the step's first call id and its signature: a hash of its calls' names
and of the shapes of what they produced, which two steps that ran the same calls share.

Memory an ``empty`` hands back in a step being hashed is zeroed there: a call that writes part of such a buffer leaves
the rest as the allocator had it, which differs between two replays of one step, and the buffer's bytes are a value of
every later call it is handed to."""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from verity_vllm.observe.pinned import (
    IDENTITY_ALIAS_OPS,
    PinnedArena,
    device_backed,
    spanned_bytes,
    storage_bytes_view,
)

__all__ = ["DIGEST", "DIGESTS", "DIGEST_INDEX", "Digests", "read_digests"]

#: a record of ``digests.bin``: the call's id, the tensor's path there (its number in ``digests.json``'s ``paths``),
#: whether it was hashed (0; 1: over the limit, 2: not readable on the host), its bytes and their SHA-512
DIGEST = np.dtype([("event", "<i8"), ("path", "<i4"), ("kind", "u1"), ("nbytes", "<i8"), ("digest", "u1", (64,))])
DIGESTS, DIGEST_INDEX = "digests.bin", "digests.json"
#: the calls that hand back memory they did not write, whose bytes are no value
UNWRITTEN = ("aten.empty", "aten.new_empty")
#: the threads a step's copies are hashed on
HASH_THREADS = 8


def read_digests(directory: Path) -> tuple[dict[str, Any], np.ndarray]:
    """A capture's digests in ``directory``: the index and the records."""
    directory = Path(directory)
    return json.loads((directory / DIGEST_INDEX).read_text()), np.fromfile(directory / DIGESTS, dtype=DIGEST)


class Digests:
    """One capture's digests, written into ``directory``. ``max_bytes`` is the most a value hashed spans and
    ``arena_bytes`` the pinned memory a step's copies wait in; ``roots`` are the storages of the model's weights and
    buffers, by address, whose bytes are no value of a step; ``timing`` and ``errors`` are the capture's, which the
    seconds spent here and a call whose values could not be taken are added to."""

    def __init__(self, directory: Path, *, max_bytes: int, arena_bytes: int, roots: set[int],
                 timing: dict[str, float], errors: list[dict]) -> None:
        self.directory, self.max_bytes, self.arena_bytes = Path(directory), max_bytes, arena_bytes
        self.roots, self.timing, self.errors = roots, timing, errors
        #: the records written so far, and each step hashed, as ``digests.json`` lists it
        self.written = 0
        self.steps: list[dict] = []
        self._arena: PinnedArena | None = None
        self._pending: list[tuple[int, int, int, Any]] = []     # the call, the path, the bytes, their host copy (an int: not hashed, its kind)
        self._rows: list[tuple] = []
        self._paths: dict[str, int] = {}
        self._views: dict[str, bool] = {}
        self._pool: ThreadPoolExecutor | None = None
        self._signature: Any = None
        self._first = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        self._file: Any = (self.directory / DIGESTS).open("wb")

    @property
    def open(self) -> bool:
        """Whether a step is being hashed."""
        return self._signature is not None

    def begin(self, first: int) -> None:
        """Hash the step that begins: ``first`` is the id its first call takes."""
        if self._arena is None:
            self._arena = PinnedArena(self.arena_bytes)
        self._signature, self._first = hashlib.sha256(), first

    def _returns_view(self, op: str) -> bool:
        """Whether ``op`` names an aten call that returns a view of what it was given: no new value."""
        known = self._views.get(op)
        if known is None:
            ns, name, overload = op.split(".", 2) if op.count(".") >= 2 else ("", "", "")
            try:
                known = ns == "aten" and bool(getattr(getattr(torch.ops.aten, name), overload).is_view)
            except (AttributeError, RuntimeError):
                known = False
            self._views[op] = known
        return known

    def call(self, step: int, eid: int, op: str, args: tuple, kwargs: dict, out: Any, bound: dict | None = None) -> None:
        """Take the values call ``eid`` of the step being hashed produced (the module's docstring) into its digests and
        its signature: a dispatcher call's by ``args``, ``kwargs`` and ``out``, a launch's by ``bound``."""
        if self._signature is None:
            return
        self._signature.update(op.encode())
        if op in IDENTITY_ALIAS_OPS or self._returns_view(op):
            return
        try:
            from torch.utils._python_dispatch import _disable_current_modes

            with _disable_current_modes():
                if op.startswith(UNWRITTEN):
                    for t in out if isinstance(out, (list, tuple)) else (out,):
                        if isinstance(t, torch.Tensor):
                            t.zero_()
                    return
                if bound is not None:
                    for k, v in bound.items():
                        if isinstance(v, torch.Tensor):
                            self._tensor(eid, f"args.{k}", v)
                    return
                if not op.startswith("aten."):
                    self._struct(eid, "args", args)
                    for k, v in kwargs.items():
                        self._struct(eid, f"kwargs.{k}", v)
                self._struct(eid, "outs", out)
        except (RuntimeError, TypeError, ValueError) as e:
            self.errors.append({"where": "digest", "step": step, "id": eid, "error": repr(e)[:300]})

    def _struct(self, eid: int, path: str, x: Any) -> None:
        if isinstance(x, torch.Tensor):
            self._tensor(eid, path, x)
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                if isinstance(v, (torch.Tensor, list, tuple)):
                    self._struct(eid, f"{path}[{i}]", v)

    def _tensor(self, eid: int, path: str, t: torch.Tensor) -> None:
        if t.numel() == 0 or t.untyped_storage().data_ptr() in self.roots:
            return
        off, nbytes = spanned_bytes(t)
        self._signature.update(b"%s:%s:%s;" % (path.encode(), str(tuple(t.shape)).encode(), str(t.dtype).encode()))
        at = self._paths.setdefault(path, len(self._paths))
        kind = 2 if device_backed(t) else 1 if nbytes > self.max_bytes else 0
        if kind:
            self._pending.append((eid, at, nbytes, kind))
            return
        arena = self._arena
        assert arena is not None
        if self._pending and not arena.fits(nbytes):
            self._hash()
        host = arena.take(nbytes)
        host.copy_(storage_bytes_view(t, off, nbytes), non_blocking=True)
        self._pending.append((eid, at, nbytes, host))

    def _hash(self) -> None:
        """Wait for the copies so far and hash them: at a step's end, and whenever they fill the pinned arena inside one."""
        t0 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.timing["sync_s"] += (t1 := time.perf_counter()) - t0
        none = bytes(64)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(HASH_THREADS)
        # hashlib hashes a buffer outside the interpreter's lock, so the copies are hashed on threads
        digests = self._pool.map(lambda x: none if isinstance(x[3], int) else hashlib.sha512(x[3].numpy()).digest(),
                                 self._pending)
        for (eid, at, nbytes, host), digest in zip(self._pending, digests):
            self._rows.append((eid, at, host if isinstance(host, int) else 0, nbytes, np.frombuffer(digest, np.uint8)))
        self._pending = []
        assert self._arena is not None
        self._arena.reset()
        self.timing["digest_s"] = self.timing.get("digest_s", 0.0) + time.perf_counter() - t1

    def end(self, step: int, next_id: int) -> None:
        """Write the digests of the step being hashed, ``step``, and list it: its place in the file, its call ids (up
        to ``next_id``, the id the next call takes) and its signature. Nothing where no step is."""
        if self._signature is None:
            return
        self._hash()
        rows = np.array(self._rows, dtype=DIGEST) if self._rows else np.zeros(0, DIGEST)
        self._file.write(rows.tobytes())
        self.steps.append({"step": step, "at": self.written, "n": len(rows), "first": self._first, "next": next_id,
                           "signature": self._signature.hexdigest()[:32], "unhashed": int((rows["kind"] != 0).sum()),
                           "bytes": int(rows["nbytes"][rows["kind"] == 0].sum())})
        self.written += len(rows)
        self._rows, self._signature = [], None

    def close(self) -> None:
        """Close the records and write the index, once."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        if self._file is not None:
            self._file.close()
            self._file = None
            (self.directory / DIGEST_INDEX).write_text(json.dumps(
                {"paths": sorted(self._paths, key=self._paths.__getitem__), "max_bytes": self.max_bytes, "steps": self.steps},
                separators=(",", ":")))
