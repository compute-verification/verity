"""Rerun a window of a served engine on a second engine, from the carried pool the window opened.

A window is the served engine's steps between two window edges, and at each edge its server kept the carried pool
(`carried_pool`). `Rerun` holds the second engine: an in-process ``LLMEngine`` built as the served one was, under the
cut's and the carried pool's plugins, started once and handed one window after another. `Rerun.window` takes a `Window`,
what serving's record says of it: the edge that opens it as kept, the requests the edge held, each request that arrived
in it with the scheduled step it arrived before, the step the window ends before and the edge serving kept there. It
starts the engine from the edge (`carried_pool.load`), adds each arrival right before its step, ends the window once
the last step it holds is scheduled (`carried_pool.end_window`) and returns what the engine made of it: its steps as the
engine's own step trace records them, the tokens each request sampled in it, and the edge the engine kept at its end,
which is serving's next edge where the rerun is exact, with the blocks of serving's pool there that the engine holds
other rows of. Before a second window the engine is emptied of the first (`carried_pool.clear`).

A window may name steps to record (``Window.record``): the rerun then runs under the adapter's observer
(`observe.capture`), on every rank, which keeps each named step's kernels with their operands and results as the Match
stage's capture keeps a workload's (its observation log and snapshots, a directory a rank). The engine must execute
eagerly for it: a compiled engine replays CUDA graphs, whose kernels no observer sees. A compiled engine pads each batch
to the size of the graph it replays, and a kernel's choice of route goes by its size, so an engine that executes eagerly
reruns a compiled engine's window on that engine's sizes (`size_as_compiled`).

A window observed whole (``Window.log``, a list) has the observer on from its first step, which a call's id then counts
from: the observer logs the calls of the named steps alone, hashes what every step's calls produce
(``Window.digest``) and keeps of a recorded step only the views named (``Window.wanted``), so two reruns of one
window give a call one id, and a full-size model's window is observed at a few times its rerun's time.

Each rank's own generators restart at a window's opening edge (`restart_generators`), so the numbers a rerun takes
from them, which no seeded request's token reads, are the same in every rerun of the window.

A window's requests are the caller's to give (their prompts, sampling parameters and, for a held one, its outputs so
far): this module reads no served record.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = ["WINDOW_SEED", "Arrival", "Rerun", "Window", "compilation_of", "observe", "observed", "restart_generators",
           "size_as_compiled"]

#: the seed a rank's own generators restart from at a window's opening edge
WINDOW_SEED = 0


@dataclass(frozen=True)
class Arrival:
    """A request that arrived in a window: before the scheduled step ``before_step``, after ``after_empty`` schedules
    that scheduled nothing since the step before it; ``reset_before``: the server emptied its prefix cache before it."""

    id: str
    prompt: Sequence[int]
    params: Any
    before_step: int
    after_empty: int = 0
    reset_before: bool = False


@dataclass(frozen=True)
class Window:
    """One window of a served engine: ``opening``, the directory of the edge that opens it; its scheduled steps, from
    ``lo`` up to ``hi``, as the served step trace numbers them, and ``empty``, the schedules that scheduled nothing
    right before ``lo``; ``held``, each request the opening edge held (its prompt, sampling parameters and outputs so
    far); ``arrivals``; and ``closing``, the directory of the edge that closes it, where serving kept it beside
    ``opening``. A request that arrived while the served engine drained for the closing edge has ``before_step == hi``.
    ``record`` names the steps of it to record, and ``into`` the directory their records are kept in, which hold
    request values; with ``roots`` they hold each rank's weights and buffers too, which a full-size model's do not fit.
    ``log``, a list, has the window observed whole (the module's docstring): the steps named and the recorded ones
    are logged; ``digest`` names the steps whose produced values are hashed (True: every step), and ``wanted``, for
    each rank, the views a recorded step keeps (`observe.capture`'s ``snapshot_wanted``)."""

    opening: Path
    lo: int
    hi: int
    empty: int
    held: Mapping[str, tuple[Sequence[int], Any, Sequence[int]]]
    arrivals: Sequence[Arrival] = ()
    closing: Path | None = None
    record: Sequence[int] = ()
    into: Path | None = None
    roots: bool = False
    log: Sequence[int] | None = None
    digest: Sequence[int] | bool = False
    wanted: Mapping[int, Mapping[int, Mapping[str, Sequence]]] | None = None


def compilation_of(args: Any) -> dict[str, Any]:
    """The compilation configuration vLLM's OpenAI server makes of the engine arguments ``args``, by the fields
    `size_as_compiled` takes."""
    from vllm.usage.usage_lib import UsageContext

    cc = args.create_engine_config(UsageContext.OPENAI_API_SERVER).compilation_config
    return {"mode": cc.mode.name, "cudagraph_mode": cc.cudagraph_mode.name,
            "cudagraph_capture_sizes": list(cc.cudagraph_capture_sizes or []),
            "max_cudagraph_capture_size": cc.max_cudagraph_capture_size, "splitting_ops": cc.splitting_ops,
            "use_inductor_graph_partition": cc.use_inductor_graph_partition}


def size_as_compiled(worker: Any, compilation: Mapping[str, Any]) -> dict[str, Any]:
    """In a worker of an engine that executes eagerly: have this rank's runner, and its drafter, size each batch as an
    engine compiled under ``compilation`` does (fields of that engine's compilation configuration, by name): padded to
    the size of the CUDA graph that engine replays for it, a full graph's requests with it, and run under that graph's
    mode. The model is still executed eagerly: an eager engine wraps no graph. Returns the rank, the mode the runner
    resolved and the sizes it pads to."""
    import copy

    from vllm.config import CompilationMode, CUDAGraphMode

    runner = worker.model_runner
    made = copy.copy(runner.compilation_config)   # its layers' contexts hold the caches: shared, never copied
    for name, value in compilation.items():
        setattr(made, name, {"mode": CompilationMode, "cudagraph_mode": CUDAGraphMode}[name][value]
                if name in ("mode", "cudagraph_mode") else value)
    drafter = getattr(runner, "drafter", None)
    dispatchers = [runner.cudagraph_dispatcher, *([drafter.cudagraph_dispatcher] if hasattr(drafter, "cudagraph_dispatcher") else [])]
    had = runner.compilation_config
    runner.compilation_config = made
    for d in dispatchers:
        d.compilation_config = made
    try:
        runner._check_and_update_cudagraph_mode([{g.backend for g in groups} for groups in runner.attn_groups],
                                                runner.kv_cache_config.kv_cache_groups)
    finally:
        runner.compilation_config = had
    mode = runner.cudagraph_dispatcher.cudagraph_mode
    if len(dispatchers) > 1 and mode.mixed_mode() != CUDAGraphMode.NONE:
        # the drafter's own rule leaves its batches unpadded on an engine that executes eagerly
        dispatchers[1].initialize_cudagraph_keys(CUDAGraphMode.PIECEWISE)
    return {"rank": int(worker.rank), "mode": mode.name, "sizes": list(made.cudagraph_capture_sizes or []),
            "largest": made.max_cudagraph_capture_size,
            "keys": {m.name: len(k) for m, k in runner.cudagraph_dispatcher.cudagraph_keys.items()},
            "drafter": dispatchers[1].cudagraph_mode.name if len(dispatchers) > 1 else None}


def restart_generators(worker: Any, seed: int) -> int:
    """In a worker: restart this rank's own generators, the process's and each device's, from ``seed``. A seeded
    request samples from the generator the runner holds for it (`carried_pool.carry_requests`); a kernel that fills a
    buffer from the rank's own generator before a request's writes it leaves numbers no token reads, which are values
    of the step all the same: restarted at the opening edge, every rerun of a window produces the same ones. Returns
    the rank."""
    import torch

    torch.manual_seed(seed)
    return int(worker.rank)


def observe(worker: Any, directory: str, steps: Sequence[int], roots: bool = False, log: Sequence[int] | None = None,
            digest: Sequence[int] | bool = False, wanted: Mapping[int, Mapping] | None = None) -> int:
    """In a worker (the executor's ``collective_rpc``): put the observer on this rank's runner. It numbers the steps
    the runner executes from here on from 0, logs each one's kernels, the drafter's too, and keeps the operands and
    results of ``steps``' under ``directory``/rank<r>, with ``roots`` the rank's weights and buffers too. With ``log``
    it logs the kernels of those steps and of ``steps`` alone; with ``digest`` it hashes what the kernels of those
    steps (True: of every step) produce; ``wanted`` names, for this rank, the views it keeps of ``steps``. Returns the
    rank. Refused on an engine that does not execute eagerly. The rank's directory also keeps what the model's layers
    attest of the kernels they run (`kernel_readback.backends_of`), which the fold of the recording reads as a run
    header's."""
    from verity_vllm.replay.build import Engine
    from verity_vllm.replay.capture import Capture, ObserverConfig
    from verity_vllm.dispatch import kernel_readback

    runner, rank = worker.model_runner, int(worker.rank)
    if not worker.vllm_config.model_config.enforce_eager:
        raise RuntimeError("the engine replays CUDA graphs, whose kernels no observer sees: a window is recorded on an "
                           "engine that executes eagerly")
    d = Path(directory) / f"rank{rank}"
    d.mkdir(parents=True, exist_ok=True)
    (d / kernel_readback.BACKENDS).write_text(json.dumps(kernel_readback.backends_of(runner.model)))
    # the observer reads an engine's runner and model, which at any tensor-parallel world are this rank's
    more: dict[str, Any] = {}
    if log is not None:
        more["log_steps"] = frozenset(log) | frozenset(steps)
    if digest is not False:
        more |= {"digest_dir": d, "digest_steps": None if digest is True else frozenset(digest)}
    if wanted is not None:
        more["snapshot_wanted"] = wanted.get(rank, {})
    observer = Capture(Engine(None, runner, runner.model, {}, {}, {}, 0.0), header=None, log_path=d / "log.jsonl.gz",
                       config=ObserverConfig(mode="record", draft=True, snapshot_steps=frozenset(steps), snapshot_dir=d,
                                             snapshot_roots=roots, **more))
    observer.install()
    worker._verity_window_observer = observer
    return rank


def observed(worker: Any) -> dict[str, Any]:
    """In a worker: take `observe`'s observer off this rank's runner, its log closed and its snapshots indexed. The
    rank, how many steps it observed, the events and snapshot bytes it wrote, each step it kept the operands of (its
    requests, tokens, events and snapshots, by number) and where it failed (``errors``, the place of each); what it
    failed with stays in the rank's directory (stats.json), which holds request values."""
    observer = worker._verity_window_observer
    del worker._verity_window_observer
    stats = observer.close()
    Path(observer.cfg.snapshot_dir, "stats.json").write_text(json.dumps(stats, default=str))
    return {"rank": int(worker.rank), "observed": stats["steps"], "events": stats["events_written"],
            "snapshot_files": stats["snapshot_files"], "snapshot_bytes": stats["snapshot_bytes"],
            **({"digests": stats["digests"], "digest_bytes": stats["digest_bytes"]} if stats.get("digests") else {}),
            "errors": [e.get("where") for e in stats["errors"]],
            "steps": [{k: s.get(k) for k in ("step", "num_reqs", "num_tokens", "events", "snapshots")}
                      for s in stats["step_times"] if s["step"] in observer.cfg.snapshot_steps]}


class Rerun:
    """The second engine (module docstring). ``engine`` has served nothing; ``clock`` times a window's load and rerun.
    `uninstall` takes this object's hooks off the engine."""

    def __init__(self, engine: Any, *, seam: Any = None, clock: Callable[[], float] = time.monotonic) -> None:
        from verity_vllm.recorder import core_gate
        from verity_vllm.recorder.hooks import Hooks
        from verity_vllm.recorder.step_trace import StepTrace

        self.engine, self.clock = engine, clock
        self.seam = core_gate.SEAM if seam is None else seam
        self.trace = StepTrace().install(engine)
        self.windows = 0
        self._pending: list[Arrival] = []
        self._record: tuple[Path, int, int, tuple] | None = None
        self._observing = False
        self._recorded: list[dict[str, Any]] | None = None
        self._hooks = Hooks(tag="window-rerun")
        self._hooks.wrap(self.trace.sched, "schedule", self._before_schedule)

    def _before_schedule(self, schedule: Callable[..., Any]) -> Callable[..., Any]:
        def wrapped(*a: Any, **kw: Any) -> Any:
            self._add_due(scheduling=True)
            self._observe_due()
            return schedule(*a, **kw)
        return wrapped

    def _observe_due(self) -> None:
        """Before a schedule call: put the observer on every rank where the next step is the first the window records.
        A worker takes its calls in order, so the observer goes on once the step before has run."""
        from verity_vllm.recorder import handle

        record = self._record
        if record is not None and self._recorded is None and not self._observing and self.trace.scheduled == record[1]:
            handle.executor(self.engine).collective_rpc(observe, args=(str(record[0]), *record[3]))
            self._observing = True

    def _observed_due(self) -> None:
        """After an engine step: take the observer off every rank once the last step the window records is scheduled,
        so that it sees that step's kernels and none of the closing edge's copy."""
        from verity_vllm.recorder import handle

        record = self._record
        if self._observing and record is not None and self.trace.scheduled > record[2]:
            self._recorded = handle.executor(self.engine).collective_rpc(observed)
            self._observing = False

    def _add(self, r: Arrival) -> None:
        from verity_vllm.recorder import handle

        if r.reset_before and not handle.scheduler(self.engine).reset_prefix_cache():
            raise RuntimeError(f"the prefix cache could not be emptied before {r.id} as the server's was: a block was "
                               "still held")
        self.engine.add_request(r.id, {"prompt_token_ids": list(r.prompt)}, r.params)

    def _add_due(self, scheduling: bool = False) -> None:
        """Add each arrival whose place in the step trace is here: before a schedule call, only one that arrived after
        as many schedules that scheduled nothing as the trace has counted since the last step."""
        pending, trace = self._pending, self.trace
        while (pending and pending[0].before_step == trace.scheduled
               and (not scheduling or pending[0].after_empty == trace.empty)):
            self._add(pending.pop(0))
        if pending and pending[0].before_step < trace.scheduled:
            raise RuntimeError(f"the rerun passed step {pending[0].before_step} before {pending[0].id} arrived")

    def window(self, w: Window) -> dict[str, Any]:
        """Rerun ``w``. The edge the engine started from (``loaded``, `carried_pool.load`'s), the window's steps by
        index (``steps``), each request's tokens sampled in it (``tokens``), the closing edge's record and the
        directory the engine kept it in (``closing``, ``closing_dir``), the seconds the load, the rerun and the
        closing pool's comparison with serving's (``w.closing``) took, and where ``w`` names steps to record, those
        steps and what each rank's observer kept of them (``recorded``: `observed`'s of each rank, whose step 0 is the
        first of them)."""
        from verity_vllm.recorder import handle
        from verity_vllm.recorder import carried_pool

        eng, trace, clock = self.engine, self.trace, self.clock
        record = sorted(set(w.record))
        self._record = self._recorded = None
        whole = w.log is not None
        named = sorted({*record, *(w.log or ()), *(() if isinstance(w.digest, bool) else w.digest)})
        if named or whole or w.digest is not False:
            low, high = (named[0], named[-1]) if named else (w.lo, w.hi - 1)
            if w.into is None or low < w.lo or high >= w.hi or (w.digest is not False and not whole):
                raise RuntimeError(f"steps {low} to {high} are recorded into {w.into}: a window records steps of its "
                                   f"own, {w.lo} up to {w.hi}, into a directory, and hashes them where it is observed whole")
            first, last = (w.lo, w.hi - 1) if whole else (record[0], record[-1])
            kept, logged, hashed = ([s - first for s in steps] for steps in (
                record, w.log if whole else (), () if isinstance(w.digest, bool) else w.digest))
            self._record = (w.into, first, last, (
                kept, w.roots, logged if whole else None, w.digest if isinstance(w.digest, bool) else hashed, w.wanted))
        boundary = self.seam.named(handle.core(eng), "boundary")
        if self.windows:
            carried_pool.clear(eng, seam=self.seam)
        self.windows += 1
        trace.place(w.lo, w.empty)
        t0 = clock()
        loaded = carried_pool.load(eng, w.opening, w.held, seam=self.seam)
        handle.executor(eng).collective_rpc(restart_generators, args=(WINDOW_SEED,))
        t1 = clock()
        trace.place(w.lo, w.empty, {h["id"] for h in loaded["held"] if h["status"] == "PREEMPTED"}
                    - set(loaded["preempted"]))
        self._pending = pending = sorted(w.arrivals, key=lambda r: r.before_step)
        first, edges = len(trace.records), len(boundary.edges)
        tokens: dict[str, list[int]] = {}
        ended = False
        while len(boundary.edges) == edges:
            if not ended and trace.scheduled >= w.hi:
                # the window's last step is scheduled: what arrived while serving drained for the edge is held there,
                # so it goes in before the cut
                while pending:
                    self._add(pending.pop(0))
                carried_pool.end_window(eng, w.closing, seam=self.seam)
                ended = True
            elif not ended and not eng.has_unfinished_requests():
                self._add_due()
                if not eng.has_unfinished_requests():
                    raise RuntimeError(f"the rerun is idle at step {trace.scheduled}, short of the closing edge at {w.hi}")
            for o in eng.step():
                tokens[o.request_id] = [int(x) for x in o.outputs[0].token_ids]
            self._observed_due()
        t2 = clock()
        handle.executor(eng).collective_rpc(carried_pool.flush)
        closing = boundary.edges[-1]
        # the engine goes on into the next window in the step that takes the edge: a token past the edge is not this
        # window's
        before = {h["id"]: h["n"] for h in loaded["held"]}
        for h in closing["held"]:
            if h["id"] in tokens:
                tokens[h["id"]] = tokens[h["id"]][:h["n"] - before.get(h["id"], 0)]
        steps = {r["step"]: r for r in trace.records[first:] if r["kind"] == "step" and w.lo <= r["step"] < w.hi}
        compare_s = closing["against"]["compare_s"] if closing["against"] else 0.0
        recorded = {"steps": record, "ranks": self._recorded} if self._record else None
        self._record = None
        return {"loaded": loaded, "load_s": t1 - t0, "wall_s": t2 - t1 - compare_s, "compare_s": compare_s, "steps": steps,
                "tokens": tokens, "closing": closing, "closing_dir": boundary.dir / f"edge-{closing['edge']}",
                "recorded": recorded}

    def uninstall(self) -> None:
        self._hooks.uninstall()
        self.trace.uninstall()
