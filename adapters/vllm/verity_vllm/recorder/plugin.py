"""The one vLLM general plugin: in every process it arms the pins; in the engine core's it writes the header, hooks the
scheduler and takes the boundaries, recording epoch after epoch into the store."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import IO, Any

from ..advice import served
from ..configuration import Configuration, load
from ..errors import Refused
from ..store import Layout
from . import hooks, pins
from .boundary import Boundaries
from .trace import Trace, header, scheduler_wrappers, versions

# the plugin's setting: a JSON object of the configuration's name, the store and the steps between two boundaries
ENV = "VERITY_VLLM_RECORD"


def register() -> None:
    """vLLM's entry point, called in every process that loads plugins: nothing where `ENV` is unset, else `start`."""
    value = os.environ.get(ENV)
    if value is None:
        return
    try:
        doc = json.loads(value)
        if sorted(doc) != ["configuration", "every_steps", "store"] or type(doc["every_steps"]) is not int \
                or doc["every_steps"] < 1 or not isinstance(doc["configuration"], str) or not isinstance(doc["store"], str):
            raise ValueError(sorted(doc))
    except (ValueError, TypeError) as e:
        raise Refused("configuration-malformed", f"{ENV}: a JSON object of configuration, store and every_steps (a "
                                                 f"positive integer): {e}") from e
    start(load(doc["configuration"]), Path(doc["store"]), doc["every_steps"], os.environ)


def start(configuration: Configuration, store: Path, every_steps: int, environ: Mapping[str, str]) -> Callable[[], None]:
    """Arm ``configuration``'s pins and hook the engine core, which records its epochs in ``store`` with a boundary
    every ``every_steps`` steps; the returned function undoes both. An engine core refuses a device or build that is
    not the configuration's (`advice.served`)."""
    disarm = pins.arm(configuration.build.vllm, configuration.build.selectors, configuration.card.capability)
    recorder = _Recorder(configuration, store, every_steps, environ)
    restore = hooks.install(configuration.build.vllm, {
        "engine-core-add-request": recorder.around_add, "engine-core-step": recorder.around_step,
        "engine-core-step-batch-queue": recorder.around_step, "block-pool-new-blocks": recorder.around_new_blocks,
        **scheduler_wrappers(recorder.trace_of)})

    def stop() -> None:
        restore()
        disarm()
    return stop


class _Recorder:
    """One process's engine core recording: the open epoch's layout, lock and trace, and the boundaries."""

    def __init__(self, configuration: Configuration, store: Path, every_steps: int, environ: Mapping[str, str]) -> None:
        self.configuration, self.store, self.every, self.environ = configuration, store, every_steps, environ
        self.core: Any = None
        self.boundaries: Boundaries | None = None
        self.layout: Layout | None = None
        self.trace: Trace | None = None
        self.advice: IO[bytes] | None = None
        self.boundary = -1                      # the open epoch's last boundary; -1 before its first
        self.since = 0                          # the step its last boundary fell before

    def trace_of(self, scheduler: Any) -> Trace | None:
        return self.trace if self.core is not None and scheduler is self.core.scheduler else None

    def adopt(self, core: Any) -> None:
        """Record ``core`` from the first request it is given or step it runs: vLLM loads plugins inside the engine
        core's own construction where the core runs in a process of its own, so no wrap of it is in force there."""
        if self.core is None:
            self.core, self.boundaries = core, Boundaries(core)
            self._open()
        elif core is not self.core:
            raise Refused("setting-mismatch", "a second engine core in one process: the store records one engine")

    def around_add(self, original: Any) -> Any:
        def add_request(core: Any, *a: Any, **kw: Any) -> Any:
            self.adopt(core)
            return original(core, *a, **kw)
        return add_request

    def around_new_blocks(self, original: Any) -> Any:
        def get_new_blocks(pool: Any, *a: Any, **kw: Any) -> Any:
            blocks = original(pool, *a, **kw)
            if self.boundaries is not None:
                self.boundaries.handed_out(pool, blocks)
            return blocks
        return get_new_blocks

    def around_step(self, original: Any) -> Any:
        def step(core: Any) -> Any:
            self.adopt(core)
            trace, layout, boundaries = self.trace, self.layout, self.boundaries
            assert trace is not None and layout is not None and boundaries is not None
            stopping = self.boundary >= 0 and layout.stop.exists()
            if self.boundary >= 0 and not stopping and trace.scheduled - self.since < self.every:
                return original(core)
            if core.batch_queue:                # drain what is in flight, scheduling nothing
                core.scheduler.has_requests = lambda: False
                try:
                    return original(core)
                finally:
                    del core.scheduler.has_requests
            waiting = boundaries.stop()
            ended = None
            if stopping:
                trace.close()
                ended = self.advice
                trace = self._open()
                for request in waiting:
                    trace.arrive(request)
            self.boundary += 1
            assert self.layout is not None
            boundaries.take(self.layout, trace, self.boundary)
            if ended is not None:
                ended.close()
            self.since = trace.scheduled
            return original(core)
        return step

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
        first = header(self.configuration, self.core, self.environ, versions(self.configuration))
        served(first, self.configuration, pins.required(self.configuration.build.vllm))
        self.layout, self.advice, self.boundary, self.since = layout, advice, -1, 0
        self.trace = Trace(self.core.scheduler, layout, advice, first)
        return self.trace
