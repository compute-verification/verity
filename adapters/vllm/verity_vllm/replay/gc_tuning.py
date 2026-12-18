"""Process-level cyclic-GC thresholds for the offline analysis processes (the Build's derives (`build`) and workload Program compose
(`global-program`), fold worker, Match checkers, `manifest build` / `build-global`), and the same thresholds for one step in
whichever process runs it (`tuned`).

Content-neutral by construction: CPython's cyclic collector only frees objects that are already unreachable; no
artifact byte, digest, verdict or population depends on WHEN it runs. What depends on it is wall time. With the
interpreter defaults (700, 10, 10) a full (gen-2) collection is triggered every time the long-lived heap has grown
25 %, and each one walks the whole resident graph, which in a fold or a derive is the graph the process is there to
build. TUNED spaces the collections out. gc.disable() is NOT the choice: the replay's cyclic garbage then stays resident.
RESIDENT is `tuned`'s for a step whose graph stays resident until it returns (a recording's step folded and named): its cycles
die young, in generation 0, or with the step, so a generation-1 collection there walks millions of survivors and frees next to
none, and RESIDENT runs none.

At exit the heap is frozen (`gc.freeze`, an atexit hook) so the interpreter's shutdown collections skip it: they walk the whole
resident graph to free memory the process is about to return anyway. Frozen
objects are still freed by reference count as the modules are torn down; a cycle the shutdown collection would have freed is
left to the OS instead, so every output of these processes is closed before `main` returns (each is written in a `with` or a
one-shot `json.dump(..., open(...))`).

VERITY_GC_THRESHOLDS
  unset / ""         -> TUNED (100000, 50, 1000), heap frozen at exit; `tuned`'s `default` for one step
  "default" / "off"  -> leave the interpreter alone (the A/B control)
  "a,b,c"            -> gc.set_threshold(a, b, c), heap frozen at exit
"""
from __future__ import annotations

import atexit
import contextlib
import gc
from collections.abc import Iterator

from verity_vllm.base import settings

__all__ = ["RESIDENT", "tune", "tuned"]

ENV = "VERITY_GC_THRESHOLDS"
TUNED = (100_000, 50, 1000)
RESIDENT = (100_000, 1_000_000, 1000)
LEAVE = ("default", "off", "none", "0")
_freeze_registered = False


def thresholds(env: str = ENV, default: tuple[int, int, int] = TUNED) -> tuple[int, int, int] | None:
    """The configured thresholds (`default` when none are), or None when the interpreter is to be left alone."""
    raw = settings.get(env)
    if raw in LEAVE:
        return None
    if not raw:
        return default
    parts = [int(x) for x in raw.split(",")]
    if len(parts) != 3 or min(parts) < 0:
        raise ValueError(f"{env}={raw!r}: want 'default' or three non-negative ints 'a,b,c'")
    return (parts[0], parts[1], parts[2])


def tune(env: str = ENV) -> tuple[int, int, int] | None:
    """Apply the configured thresholds to THIS process and freeze its heap at exit; return the thresholds, or None when the
    interpreter is left alone."""
    global _freeze_registered
    th = thresholds(env)
    if th is None:
        return None
    gc.set_threshold(*th)
    if not _freeze_registered:
        atexit.register(gc.freeze)
        _freeze_registered = True
    return th


@contextlib.contextmanager
def tuned(env: str = ENV, default: tuple[int, int, int] = TUNED) -> Iterator[tuple[int, int, int] | None]:
    """The configured thresholds for one step that builds a large resident graph in whichever process runs it (a rank's Program
    load: a5's rank processes, the TP serving rows, the CPU replay; a recording's step folded and named, `check.match.recorded`), the
    process's own restored after it; the heap is not frozen."""
    th = thresholds(env, default)
    saved = gc.get_threshold()
    if th is not None:
        gc.set_threshold(*th)
    try:
        yield th
    finally:
        gc.set_threshold(*saved)
