"""An epoch's record, written while vLLM's own server serves: `register`, a vLLM general plugin.

With ``VERITY_EPOCH`` set, a JSON object (`epoch_config`), the engine core keeps under its ``dir`` what
`verity_vllm.adapter` reads back as an epoch:

- `ADVICE`: the advice, the scheduler's step trace (`verity_vllm.recorder.step_trace.StepTrace`) without the request
  values, written as it happens by a thread of its own: every arrival (its sampling as the kinds the sampler routes it
  by), step, boundary and reset of the prefix cache, then the epoch's ``close``, which holds the seconds the records
  took on the engine's thread;
- `VALUES`: the request values beside it, written by the same thread (`step_trace.split`): each arrival's prompt ids,
  sampling parameters and end token by request, and the ids each step emitted and the stop each request finished at
  by step;
- `BOUNDARIES`: the K/V cache at each boundary (`verity_vllm.recorder.carried_pool`): boundary 0 before the engine's
  first step, then one at each cut (`verity_vllm.recorder.cut_plugin`, `CUT` its log), ``every_s`` seconds or
  ``every_steps`` scheduler steps apart; at each, every request is stopped and what the steps since the last one wrote
  of the cache is copied to host memory, each rank its share where ``shard`` is true (the ranks hold equal K/V).

The epoch closes once the file `CLOSE` appears in ``dir``, which the engine core looks for every `LOOK_S` seconds: its
next step takes the epoch's last boundary, the trace ends there, and the engine serves on with no boundary and no
record. An engine core records one epoch, so ``VERITY_EPOCH`` replaces ``VERITY_CUT`` and ``VERITY_CARRIED_POOL``, whose
edges it adds itself.

vLLM loads its general plugins in each of its processes, so this module imports only the stdlib, `verity_vllm.base.settings`
and modules that do the same; `register` imports vLLM once ``VERITY_EPOCH`` is set.
"""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from verity_vllm.base import settings
from verity_vllm.recorder.carried_pool import CarriedPool, trace_of

__all__ = ["ADVICE", "BOUNDARIES", "CIRCUIT", "CLOSE", "CUT", "EPOCH_ENV", "LOOK_S", "VALUES", "Boundary", "epoch_config",
           "make", "record", "register"]

#: `register`'s configuration, a JSON object (`epoch_config`)
EPOCH_ENV = "VERITY_EPOCH"
#: an epoch's files under its directory: the advice, the request values beside it, the circuit description compiled
#: from the advice, each boundary's K/V cache, the cut's log, and the file whose presence closes the epoch at its next
#: boundary
ADVICE, VALUES, CIRCUIT, BOUNDARIES, CUT, CLOSE = "advice.jsonl", "values.jsonl", "circuit.jsonl", "boundaries", "cut", "close"
#: the seconds between two looks for `CLOSE`, on the engine core's thread
LOOK_S = 1.0


def epoch_config(environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    """``VERITY_EPOCH``'s JSON object (in ``environ``, by default the process environment), None where it isn't set:
    ``dir`` (a directory, which holds request values), exactly one of ``every_s`` (a positive number) and
    ``every_steps`` (a positive integer), ``shard`` (false by default) and ``hold_s`` (the cut's, 30 by default)."""
    cfg = settings.get(EPOCH_ENV, environ)
    if cfg is None:
        return None
    if not isinstance(cfg, dict) or not isinstance(cfg.get("dir"), str) or not cfg["dir"]:
        raise ValueError(f"{EPOCH_ENV}: a JSON object with dir, a directory, not {str(cfg)[:80]!r}")
    if unknown := set(cfg) - {"dir", "every_s", "every_steps", "shard", "hold_s"}:
        raise ValueError(f"{EPOCH_ENV}: unknown keys {sorted(unknown)}")
    s, n = cfg.get("every_s"), cfg.get("every_steps")
    if (s is None) == (n is None) or (s is not None and not (isinstance(s, (int, float)) and s > 0)) \
            or (n is not None and not (type(n) is int and n > 0)):
        raise ValueError(f"{EPOCH_ENV}: one of every_s, a positive number, and every_steps, a positive integer, not "
                         f"every_s={s!r} and every_steps={n!r}")
    if type(cfg.get("shard", False)) is not bool:
        raise ValueError(f"{EPOCH_ENV}: shard is true or false, not {cfg['shard']!r}")
    return {"dir": cfg["dir"], "every_s": None if s is None else float(s), "every_steps": n,
            "shard": cfg.get("shard", False), "hold_s": float(cfg.get("hold_s", 30.0))}


class Boundary(CarriedPool):
    """A serving engine core's boundaries (`carried_pool.CarriedPool` from boundary 0 on), until the epoch closes. Once
    the file ``close`` exists, looked for every `LOOK_S` seconds of ``clock``, the cut is due at the next step, and the
    boundary taken with it is the epoch's last: the scheduler's trace is closed there, the cut falls due no more and no
    boundary is taken."""

    def __init__(self, directory: Path, shard: bool, cut_of: Callable[[Any], Any], close: Path,
                 clock: Callable[[], float] = time.monotonic) -> None:
        super().__init__(directory, shard, cut_of, clock, first=True)
        self.close, self.closing, self.closed = close, False, False
        self._looked = -math.inf

    def due(self, core: Any) -> bool:
        if self.closed:
            return False
        due = super().due(core)
        if not self.closing and self.edge and (now := self.clock()) - self._looked >= LOOK_S:
            self._looked = now
            if self.close.exists():
                self.closing = True
                if not due:
                    # the cut was asked before this edge and said it wasn't due: it is at the next step, with this edge
                    self.cut_of(core).next_due = 0.0
        return due

    def take(self, core: Any, drained: Any) -> None:
        super().take(core, drained)
        if self.closing:
            self.closed = True
            self.cut_of(core).next_due = math.inf
            if (trace := trace_of(core.scheduler)) is not None:
                trace.close()


def make(cfg: Mapping[str, Any]) -> Callable[[Any], Boundary]:
    """``cfg``'s (`epoch_config`'s) boundary maker for the seam: ``make(cfg)(core)`` is the core's `Boundary`."""
    def for_core(core: Any) -> Boundary:
        from verity_vllm.recorder.core_gate import SEAM

        d = Path(cfg["dir"])
        (d / BOUNDARIES).mkdir(parents=True, exist_ok=True)
        edge = Boundary(d / BOUNDARIES, cfg["shard"], lambda c: SEAM.named(c, "cut"), d / CLOSE)
        edge.watch(core.scheduler.kv_cache_manager.block_pool)
        return edge
    return for_core


def record(sched: Any, directory: Path) -> Any:
    """Put the epoch's advice recorder on the scheduler ``sched``: its step trace with ids, written by a thread of its
    own as two files, the advice to ``directory``/`ADVICE` and the request values to ``directory``/`VALUES`, each
    reset of the prefix cache a record of it. Refused where the directory already holds either: an epoch is one
    engine's."""
    from verity_vllm.recorder.hooks import Hooks
    from verity_vllm.recorder.step_trace import StepTrace

    path, values = Path(directory) / ADVICE, Path(directory) / VALUES
    for p in (path, values):
        if p.exists():
            raise RuntimeError(f"{p} exists: an epoch's directory holds one engine's record, so give this engine its own")
    trace = StepTrace(path, clock=time.time, writer=True, keep=False, ids=True, timer=time.perf_counter,
                      values=values).install(sched)

    def noted(reset: Callable[..., bool]) -> Callable[..., bool]:
        def reset_prefix_cache(*a: Any, **kw: Any) -> bool:
            done = reset(*a, **kw)
            if done:
                trace.reset()
            return done
        return reset_prefix_cache
    Hooks(tag="epoch").wrap(sched, "reset_prefix_cache", noted)
    return trace


_REGISTERED: list[Any] = []


def register() -> None:
    """The epoch's record, as a vLLM general plugin (entry point group ``vllm.general_plugins``, run in each of its
    processes): with ``VERITY_EPOCH`` set (`epoch_config`), every scheduler this process builds gets the advice
    recorder (`record`) and its engine core's seam the cut and the epoch's boundaries (`make`). Idempotent."""
    cfg = epoch_config()
    if cfg is None or _REGISTERED:
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    from verity_vllm.recorder.core_gate import SEAM
    from verity_vllm.recorder.hooks import Hooks
    from verity_vllm.recorder import cut_plugin

    d = Path(cfg["dir"])

    def recorded(init: Callable[..., None]) -> Callable[..., None]:
        def __init__(self: Any, *a: Any, **kw: Any) -> None:
            init(self, *a, **kw)
            record(self, d)
        return __init__
    hooks = Hooks(tag="epoch")
    hooks.wrap(Scheduler, "__init__", recorded)
    SEAM.edge("cut", cut_plugin.make({"every_s": cfg["every_s"], "every_steps": cfg["every_steps"],
                                      "hold_s": cfg["hold_s"], "log": str(d / CUT), "feed": None}))
    SEAM.edge("boundary", make(cfg))
    _REGISTERED.append(hooks)
