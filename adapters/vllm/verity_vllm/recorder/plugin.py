"""The one vLLM general plugin: in every process it arms the pins; in the engine core's it writes the header, hooks the
scheduler and takes the boundaries, recording epoch after epoch into the store."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from ..advice import check_served
from ..configuration import Configuration, load
from ..errors import Refused
from ..store import Layout
from . import arming, hooks
from .boundary import Boundaries
from .arming import Serving
from .trace import Trace, header, versions

# the plugin's setting: a JSON object of the configuration's name, the store, the steps between two boundaries and the
# `Extensions` serving reads, as ``module:attribute``: the one the adapter is given
ENV = "VERITY_VLLM_RECORD"
_KEYS = ["configuration", "every_steps", "extensions", "store"]


def register() -> None:
    """vLLM's entry point, called once in every process that loads plugins: `record` of this process's environment
    where it serves, `arming.replay` where it is a second engine's. Refused ``configuration-malformed`` for both."""
    if ENV in os.environ and arming.REPLAY in os.environ:
        raise Refused("configuration-malformed", f"{ENV} beside {arming.REPLAY}: a process records or replays")
    record(os.environ)
    arming.replay(os.environ)


def record(environ: Mapping[str, str]) -> Callable[[], None] | None:
    """Nothing where ``environ`` does not set `ENV`, else `start` as it states. Refused ``configuration-malformed``
    for a setting of other keys or types, or extensions that are not an importable `Extensions`."""
    value = environ.get(ENV)
    if value is None:
        return None
    try:
        doc = json.loads(value)
        if not isinstance(doc, dict):
            raise ValueError("expected a JSON object")
        deferred = doc.pop("deferred", False)
        if type(deferred) is not bool or sorted(doc) != _KEYS or \
                type(doc["every_steps"]) is not int or doc["every_steps"] < 1 \
                or not all(isinstance(doc[k], str) for k in ("configuration", "extensions", "store")):
            raise ValueError(sorted(doc))
    except (ValueError, TypeError) as e:
        raise Refused("configuration-malformed", f"{ENV}: a JSON object of configuration, store, extensions "
                                                 f"(module:attribute) and every_steps (a positive integer), optional deferred "
                                                 f"(boolean): {e}") from e
    configuration = load(doc["configuration"])
    return start(configuration, Path(doc["store"]), doc["every_steps"], environ,
                 arming.named(ENV, doc["extensions"]).serving(configuration.build.vllm), deferred=deferred)


def start(configuration: Configuration, store: Path, every_steps: int, environ: Mapping[str, str],
          serving: Serving, *, deferred: bool = False) -> Callable[[], None]:
    """Arm ``serving``'s pins and hook the engine core through its API, which records its epochs in ``store`` with a
    boundary every ``every_steps`` steps; the returned function undoes both. An engine core refuses a device or build
    that is not the configuration's (`advice.check_served`)."""
    disarm = arming.arm(configuration, serving)
    recorder = Recorder(configuration, store, every_steps, environ, serving, deferred=deferred)
    restore = hooks.install(serving.sites, serving.api.wrappers(recorder))

    def stop() -> None:
        restore()
        disarm()
    return stop


class Recorder:
    """One process's engine core recording through ``serving``'s API: the open epoch's layout, lock and trace, and
    the boundaries. The build's wrappers (`VllmApi.wrappers`) call it."""

    def __init__(self, configuration: Configuration, store: Path, every_steps: int, environ: Mapping[str, str],
                 serving: Serving, *, deferred: bool = False) -> None:
        self.deferred = deferred
        self.configuration, self.store, self.every, self.environ = configuration, store, every_steps, environ
        self.serving, self.api = serving, serving.api
        self.core: Any = None
        self.boundaries: Boundaries | None = None
        self.layout: Layout | None = None
        self.trace: Trace | None = None
        self.advice: IO[bytes] | None = None
        self.boundary_number = -1               # the open epoch's last boundary; -1 before its first
        self.since = 0                          # the step its last boundary fell before

    def trace_of(self, scheduler: Any) -> Trace | None:
        return self.trace if self.core is not None and scheduler is self.core.scheduler else None

    def adopt(self, core: Any) -> None:
        """Adopt ``core`` at its first request or step, even if trace creation is deferred. vLLM loads plugins inside the engine
        core's own construction where the core runs in a process of its own, so no wrap of it is in force there."""
        if self.core is None:
            self.core, self.boundaries = core, Boundaries(core, self.api)
        elif core is not self.core:
            raise Refused("setting-mismatch", "a second engine core in one process: the store records one engine")

        if self.trace is None:
            if self.deferred:
                # Keep tracking allocations from the first admission so boundary zero includes warm KV rows.
                if not (self.store / "start").exists():
                    return
                if core.batch_queue or core.scheduler.requests:
                    raise Refused("boundary-unrecordable", "deferred recording requires a drained engine")
            self._open()

    def handed_out(self, pool: Any, blocks: Sequence[int]) -> None:
        if self.boundaries is not None:
            self.boundaries.handed_out(pool, blocks)

    def due(self, core: Any) -> bool:
        """Whether a boundary falls before ``core``'s next step: the epoch's first, one every ``every_steps`` steps, or
        the epoch asked to stop."""
        self.adopt(core)
        if self.trace is None:
            return False
        assert self.layout is not None
        return self.boundary_number < 0 or self.layout.stop.exists() or \
            self.trace.scheduled - self.since >= self.every

    def boundary(self) -> None:
        """With nothing in flight: the boundary `due` found, closing the epoch and opening the next where asked."""
        trace, layout, boundaries = self.trace, self.layout, self.boundaries
        assert trace is not None and layout is not None and boundaries is not None
        stopping = self.boundary_number >= 0 and layout.stop.exists()
        waiting = boundaries.stop()
        ended = None
        if stopping:
            trace.close()
            ended = self.advice
            trace = self._open()
            for w in waiting:
                trace.arrive(self.api.arrival(w.request))
        self.boundary_number += 1
        assert self.layout is not None
        boundaries.take(self.layout, trace, self.boundary_number)
        if ended is not None:
            ended.close()
        self.since = trace.scheduled

    def _open(self) -> Trace:
        """The next epoch: its directory, its advice locked, and its header. The last epoch's advice stays locked: the
        caller releases it once the next epoch's boundary 0 is written."""
        n = 0
        while True:
            try:
                (self.store / str(n)).mkdir(parents=True)
                break
            except FileExistsError:
                n += 1
        layout = Layout(self.store / str(n))
        advice = open(layout.advice, "xb")
        try:
            fcntl.flock(advice, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            advice.close()
            raise Refused("setting-mismatch", f"{layout.advice} is locked by another engine: {e}") from e
        first = header(self.configuration, self.core, self.environ, versions(self.configuration, self.api), self.serving)
        check_served(first, self.configuration, [p.name for p in self.serving.pins])
        self.layout, self.advice, self.boundary_number, self.since = layout, advice, -1, 0
        self.trace = Trace(self.core.scheduler, layout, advice, first)
        return self.trace
