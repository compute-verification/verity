"""The serve-tax arms' changes to vLLM's own OpenAI server, as a vLLM general plugin (`register`, entry point group
``vllm.general_plugins``, run in each of the server's processes): with ``VERITY_SERVETAX`` set (a JSON object: ``out``, the
directory its files go to, ``private``, the directory on the node for its files that hold request values (`_kept`:
``private``/server/), ``window_s``, and a true value for each change), every V1 scheduler built in the process gets

- ``record``: the scheduler's step trace (`verity_vllm.engine.step_trace.StepTrace`, the recorder serve-openai uses), its
  records stamped with the wall clock and written by a thread of its own to ``private``/server/``step_trace.PID.jsonl``;
- ``ids``: `ServedIds`, each request's prompt ids and the ids it was served, a line a request when it finishes, written
  by a thread of its own to ``private``/server/``ids.PID.jsonl``: what a replay of a pass is given and compared with
  where the client that sent it keeps neither (vLLM's own);
- ``to_length``: each request decoded to its ``max_tokens`` (`to_length`), as vLLM decodes one sent with
  ``ignore_eos``, for requests that come through the network attester, whose id request has no such field;
- ``idle_reset``: `IdleReset`, the prefix cache emptied for a request that arrives after the scheduler has held none
  for `IDLE_RESET_S`, each reset a line of ``prefix_resets.PID.jsonl``: a load's passes each start from an empty
  cache on a server whose reset route the client can't reach (the certified tick's server answers its allow-list);
- ``tokens``: `TokenCommit`, each window's tokens (every prompt id at its request's arrival and every sampled id) committed
  in ``rows-sha512`` rows on a thread of its own when the window closes, its roots in ``tokens.PID.jsonl``;
- ``boundary_rows`` (an object: ``check``, ``per_prompt``, ``per_output``, ``window_s``, ``drained``, ``inline``,
  ``verdicts``, ``ids``): the
  two-stage audit's boundary commitment (`verity_vllm.pipeline.boundary_windows.BoundaryWindows`), each window's finished
  requests committed by size class as the window closes, each class's public part in ``boundary.PID.jsonl``. A class's
  directory holds its requests' tokens and its salts, which are values: it goes under ``private``, the configuration's
  directory for what never leaves the node (``private``/boundary/), and under ``out`` only where none is named. With
  ``tables`` in it (``private``, ``layers``, ``capacity``, ``timeout_s``), each span's latent history tables too: rank 0
  of Model Runner V2 reads each step's rows (`_tables_runner`) and builds each class's tables once the window assigns
  its slots, keeping their rows and salts under the ``private`` it names, never under ``out`` or the run's directory. An
  engine whose cache can't hold the tables' row is refused as it starts, when the runner binds its caches (`_tables_guard`).
  With ``logits`` in it (``private``, ``timeout_s``), the logits each id of a class of ``ids`` was selected from too:
  rank 0 of Model Runner V2 keeps each emitting request's row at its sampler (`_logits_runner`) and commits each class's
  once the window sends it its spans, keeping their rows and salts under the ``private`` it names;
- ``autotune``: every process reads and writes FlashInfer's autotune results (vLLM's `resolve_flashinfer_autotune_file`)
  in ``autotune_configs.json`` of vLLM's directory override (`AUTOTUNE_ENV`), whatever its config hash
  (`_autotune_file`): a replay's engine, whose hash is not the served one's, runs the tactics put there, the served
  engine's, instead of timing its own;

and with ``edges_s`` (seconds after the first request whose id holds ``edge_tag``) or ``every_s`` (an edge each
``every_s`` seconds of a load's serving) every engine core takes a replay block's boundary state at each edge
(`edges_of`, `boundary.Edges`): it drains, takes the state between two steps, and goes on. Each edge's record
(`edges.PID.jsonl`: the drain, the pause and its parts, the KV pool's root, sizes, and unless ``busy`` is false the GPU's
busy time each step since the last edge) is written off the engine loop. With the uniprocess executor, so are its
`boundary.dump_core` and block fingerprints (``private``/server/edges/) and its state (``kv_dir``, by default that
directory, /edge-K.state.pkl, beside the KV pool's salt file, `boundary.SALTS`), and the KV pool's bytes at the edges ``save_kv`` names to ``kv_dir``/edge-K.kv; from the first edge ``save_kv`` names to the last edge, each
step's sampled tokens and their logprobs' bits go to ``private``/server/edges/outputs.PID.jsonl. With a tensor-parallel executor each
rank keeps its part in its own process (`ranks_take`), copied to host memory on the ranks ``kv_copy`` names.

The tick's plugin (`verity_vllm.pipeline.scheme_plugin`) is a separate entry point, loaded after this one, so its gate wraps
the scheduler outside these.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

ENV = "VERITY_SERVETAX"
#: vLLM's directory override for FlashInfer's autotune results
AUTOTUNE_ENV = "VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR"
#: how long a scheduler holds no request before `IdleReset` empties the prefix cache for the next. A client's passes
#: are further apart than this (`serve_tax.IDLE_S`); a scheduler that sits empty this long inside a pass is emptied
#: there too, which the record of the resets shows
IDLE_RESET_S = 5.0

_PLUGIN: list[Any] = []


def config(environ: Mapping[str, str] | None = None) -> dict[str, Any] | None:
    raw = (os.environ if environ is None else environ).get(ENV)
    if not raw:
        return None
    cfg = json.loads(raw)
    if not isinstance(cfg, dict) or not cfg.get("out"):
        raise ValueError(f"{ENV}: a JSON object with out and the changes to make, not {raw[:80]!r}")
    return cfg


def to_length(request: Any) -> None:
    """Hold a request to its ``max_tokens``, as vLLM holds one sent with ``ignore_eos``: its sampling parameters say
    so, name no end-of-sequence id, and keep no stop id. vLLM's scheduler stops a request at the parameters'
    end-of-sequence id, at one of their stop ids, or at its length; for a request sent without ``ignore_eos`` its
    front end sets the first to the tokenizer's and adds the generation config's to the second. The canonical id
    request has no ``ignore_eos`` and no stop ids of its own, so with both cleared a request that came as one stops
    where the same request sent to vLLM itself with ``ignore_eos`` stops, at its length. A request without sampling
    parameters (pooling) is left as it is."""
    params = getattr(request, "sampling_params", None)
    if params is not None:
        params.ignore_eos = True
        params._eos_token_id = None
        params.stop_token_ids = []


class IdleReset:
    """The prefix cache emptied between a client's passes, from inside the engine: `arrive`, before each request is
    added, resets it (the scheduler's ``reset_prefix_cache``) where the scheduler holds no request and has held none
    for ``idle_s`` seconds, or ever; `step`, after each step's output, notes that it held one. A reset is the dev
    server's ``POST /reset_prefix_cache`` between loads; ``sink`` takes each one's record: when, the seconds idle
    before it, and whether the scheduler said every block was free."""

    def __init__(self, sched: Any, sink: Callable[[dict], None], idle_s: float = IDLE_RESET_S,
                 clock: Callable[[], float] = time.monotonic, now: Callable[[], float] = time.time) -> None:
        self.sched, self.sink, self.idle_s, self.clock, self.now = sched, sink, idle_s, clock, now
        self.busy_at: float | None = None

    def arrive(self) -> None:
        t = self.clock()
        idle = None if self.busy_at is None else t - self.busy_at
        if not self.sched.has_requests() and (idle is None or idle >= self.idle_s):
            self.sink({"t": self.now(), "idle_s": idle and round(idle, 3), "reset": bool(self.sched.reset_prefix_cache())})
        self.busy_at = t

    def step(self) -> None:
        self.busy_at = self.clock()


#: vLLM's OpenAI server's engine request id around the client's X-Request-Id: ``cmpl-{X-Request-Id}-{choice}-{8 hex}``
ENGINE_ID = re.compile(r"^(?:cmpl|chatcmpl)-(.+)-\d+-[0-9a-f]{8}$")


#: vLLM's client's pass and user at the end of a request id's run (`serve_tax.load_tag`'s ``-r{rep}``, a user's ``-u{j}``)
PASS_USER = re.compile(r"-r\d+(?:-u\d+)?$")


def edge_load(key: tuple[str, int] | None) -> str | None:
    """The load whose serving an edge's period counts: ``key``'s run without vLLM's client's pass and user, so that a
    load's passes and users are one count."""
    return PASS_USER.sub("", key[0]) if key else None


def release_key(engine_id: str) -> tuple[str, int] | None:
    """(run, n) from an X-Request-Id ``{run}-{n}`` inside the server's engine id."""
    m = ENGINE_ID.match(engine_id)
    run, _, n = (m.group(1) if m else engine_id).rpartition("-")
    return (run, int(n)) if run and n.isdigit() else None


class TokenCommit:
    """Each window's tokens, 4 bytes each (little-endian u32) in the order the engine core saw them, committed as
    ``rows-sha512`` rows under fresh salts (`step_rows.tensor_root`) on a thread of its own when the window
    closes (`tick`, at the first schedule ``window_s`` after it opened, and at exit). ``sink`` gets each window's record."""

    def __init__(self, window_s: float, sink: Callable[[dict], None], clock: Callable[[], float] = time.monotonic,
                 commit: Callable[[int, bytes], bytes] | None = None) -> None:
        self.window_s, self.sink, self.clock, self.commit = float(window_s), sink, clock, commit or rows_root
        self.window = 0
        self.opened = clock()
        self.tokens: list[int] = []
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._work, name="token-commit", daemon=True)
        self.thread.start()

    def prompt(self, request: Any) -> None:
        self.tokens.extend(request.prompt_token_ids or ())

    def sampled(self, outputs: Any) -> None:
        for eco in (outputs or {}).values():
            for o in getattr(eco, "outputs", None) or ():
                if o.new_token_ids:
                    self.tokens.extend(o.new_token_ids)

    def tick(self) -> None:
        if self.clock() - self.opened >= self.window_s:
            self.close()

    def close(self) -> None:
        tokens, self.tokens = self.tokens, []
        self.jobs.put((self.window, self.opened, self.clock(), tokens))
        self.window += 1
        self.opened = self.clock()

    def _work(self) -> None:
        import array

        while (job := self.jobs.get()) is not None:
            window, opened, closed, tokens = job
            t = time.perf_counter()
            data = array.array("I", tokens).tobytes()
            root = self.commit(window, data)
            self.sink({"window": window, "tokens": len(tokens), "bytes": len(data), "root": root.hex(), "open_s": opened,
                       "close_s": closed, "hash_s": round(time.perf_counter() - t, 6)})

    def stop(self) -> None:
        if self.tokens:
            self.close()
        self.jobs.put(None)
        self.thread.join()


class ServedIds:
    """Each request's prompt ids and the ids the engine core sampled for it, in the order it saw them: ``sink`` gets a
    request's line (``id``, its engine id, first; ``prompt_ids``; ``output_ids``) with the output that finishes it. A
    request finished from outside the scheduler (aborted) has no line, and its ids are dropped (`dropped`)."""

    def __init__(self, sink: Callable[[dict], None]) -> None:
        self.sink = sink
        self.open: dict[str, tuple[list[int], list[int]]] = {}

    def prompt(self, request: Any) -> None:
        self.open.setdefault(request.request_id, (list(request.prompt_token_ids or ()), []))

    def sampled(self, outputs: Any) -> None:
        for eco in (outputs or {}).values():
            for o in getattr(eco, "outputs", None) or ():
                kept = self.open.get(o.request_id)
                if kept is None:
                    continue
                kept[1].extend(o.new_token_ids or ())
                if o.finish_reason is not None:
                    del self.open[o.request_id]
                    self.sink({"id": o.request_id, "prompt_ids": kept[0], "output_ids": kept[1]})

    def dropped(self, requests: Iterable[Any]) -> None:
        for r in requests or ():
            self.open.pop(r.request_id, None)


class RecordModes:
    """The record switched between a load's passes, for its cost read on one engine (``record_modes``, `serve_tax.py run
    --record-modes`): the file ``file`` names the mode, which a thread of its own reads every `POLL_S`: ``off`` (the step
    trace and the served ids record nothing), ``full`` (each trace record kept in memory and encoded on the engine thread,
    as the trace did before ``keep``) or ``lean`` (the trace as servers build it). At each change ``sink`` gets the mode
    left: its steps, the engine thread's seconds in the step records (``record_s``), in every trace record's emit
    (``emit_s``, the step records' included) and in the served ids (``ids_s``), the garbage collector's collections and
    seconds, and each record file's size. A trace so switched is no record of the serve: no replay reads it."""

    POLL_S = 0.25
    MODES = ("off", "full", "lean")

    def __init__(self, file: Path, sink: Callable[[dict], None], clock: Callable[[], float] = time.perf_counter,
                 poll: bool = True) -> None:
        import gc

        self.file, self.sink, self.clock = Path(file), sink, clock
        self.files: list[Path] = []
        self.mode, self.tally, self._gc_t = self._read() or "lean", self._zero(), 0.0
        gc.callbacks.append(self._gc)
        if poll:
            threading.Thread(target=self._poll, name="record-modes", daemon=True).start()

    @staticmethod
    def _zero() -> dict[str, float]:
        return dict.fromkeys(("steps", "record_s", "emit_s", "ids_s", "gc_n", "gc_gen2", "gc_s"), 0)

    def _read(self) -> str | None:
        mode = self.file.read_text().strip() if self.file.exists() else ""
        if not mode:
            return None
        if mode not in self.MODES:
            raise RuntimeError(f"{self.file}: record mode {mode!r}, not one of {self.MODES}")
        return mode

    def _gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t = self.clock()
            return
        self.tally["gc_s"] += self.clock() - self._gc_t
        self.tally["gc_n"] += 1
        self.tally["gc_gen2"] += info.get("generation") == 2

    def _poll(self) -> None:
        stop = threading.Event()
        while not stop.wait(self.POLL_S):
            self.check()

    def check(self) -> None:
        """The file's mode applied, and the mode left told to ``sink``, where it changed."""
        mode = self._read()
        if mode is not None and mode != self.mode:
            left, self.tally = self.tally, self._zero()
            self.sink({"t": time.time(), "mode": self.mode, "next": mode, **left,
                       "bytes": {p.name: p.stat().st_size for p in self.files if p.exists()}})
            self.mode = mode

    def _timed(self, key: str, f: Callable[..., Any]) -> Callable[..., Any]:
        def timed(*a: Any) -> Any:
            if self.mode == "off":
                return None
            t = self.clock()
            try:
                return f(*a)
            finally:
                self.tally[key] += self.clock() - t
        return timed

    def trace(self, trace: Any) -> None:
        from verity_vllm.engine import step_trace as ST

        record, emit, emit_step = trace._record_step, trace._emit, trace._emit_step

        def record_step(*a: Any) -> None:
            self.tally["steps"] += 1
            record(*a)

        def emit_full(rec: dict) -> None:
            if self.mode != "full":
                return emit(rec)
            if trace.clock is not None and rec["kind"] in ("arrive", "step"):
                rec["t"] = trace.clock()
            trace.records.append(rec)
            trace._lines.append((ST.record_line(rec), rec["kind"] in ("step", "header", "window")))
            return None

        def emit_step_full(seen: tuple) -> None:
            if self.mode != "full":
                return emit_step(seen)
            return emit_full(ST._step_record(seen, ST._UNTIMED))

        trace._record_step, trace._emit, trace._emit_step = (self._timed("record_s", record_step), self._timed("emit_s", emit_full),
                                                             self._timed("emit_s", emit_step_full))
        self.files.append(trace.path)

    def ids(self, ids: ServedIds, path: Path) -> None:
        ids.prompt, ids.sampled, ids.dropped = (self._timed("ids_s", f) for f in (ids.prompt, ids.sampled, ids.dropped))
        self.files.append(path)


def rows_root(window: int, data: bytes) -> bytes:
    """``data``'s root as ``rows-sha512`` rows (`step_rows.tensor_root`) under fresh salts."""
    from verity_vllm.commit import step_rows

    entry = ["tokens", "u32", [len(data) // 4], len(data)]
    return step_rows.tensor_root(bytes(step_rows.ID_BYTES), window, entry, data, step_rows.fresh_tensor_salts(len(data)))


def _public(cfg: Mapping[str, Any]) -> tuple[Path, ...]:
    """The directories whose files leave the node: the serve's records and the run's own."""
    from verity_config.settings import SHARED

    return tuple(Path(p) for p in (cfg["out"], SHARED.RESEARCH_RUN_DIR) if p)


def _tp_rank() -> int:
    from vllm.distributed import get_tensor_model_parallel_rank

    return get_tensor_model_parallel_rank()


def rank0_tables(runner: Any, cfg: Mapping[str, Any]) -> tuple[Any, Any, Any]:
    """Rank 0's history tables on ``runner``: its step hook at the configured layers, the channel to the boundary
    commitment and the builder that answers it on the runner's device, keeping each table's rows and salts."""
    from verity_vllm.pipeline import boundary_tables as BT

    tc, public = cfg["boundary_rows"]["tables"], _public(cfg)
    hook = BT.StepHook(runner.model, layers=BT.layers_of(tc["layers"]))
    keep = BT.Kept.of(tc, *public)
    return hook, BT.Channel.of(tc, *public), BT.Builder(hook.latents, device=runner.device, keep=keep)


def _tables_guard(initialize: Callable[..., Any], cfg: Mapping[str, Any],
                  rank: Callable[[], int] = _tp_rank) -> Callable[..., Any]:
    """Model Runner V2's ``initialize_kv_cache``, then, on rank 0, the history tables' guard on the caches it bound
    (`boundary_tables.StepHook`'s: an MLA cache that doesn't hold the tables' row, a configured layer that is no MLA
    layer). A refusal stops the engine as it starts, before it serves a request."""
    def initialize_kv_cache(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = initialize(self, *args, **kwargs)
        if getattr(self, "kv_caches", None) and rank() == 0:
            from verity_vllm.pipeline import boundary_tables as BT

            BT.StepHook(self.model, layers=BT.layers_of(cfg["boundary_rows"]["tables"]["layers"]))
        return out
    return initialize_kv_cache


def _tables_runner(execute: Callable[..., Any], cfg: Mapping[str, Any], capturing: Callable[[], bool] | None = None,
                   rank: Callable[[], int] = _tp_rank, start: bool = True) -> Callable[..., Any]:
    """Model Runner V2's ``execute_model``, then, on rank 0, `boundary_tables.StepHook.after` on the step. Its tables
    start at the first step with a KV cache outside a capture and a dummy run, as the edge's do, with the builder
    answering the boundary commitment's channel on a thread of its own (``start``). A step whose tables can't start
    raises, and so does every step after it: no step is served with the tables off."""
    state: dict[str, Any] = {}
    if capturing is None:
        import torch

        capturing = torch.cuda.is_current_stream_capturing

    def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        out = execute(self, scheduler_output, *args, **kwargs)
        if kwargs.get("dummy_run") or not getattr(self, "kv_caches", None) or capturing():
            return out
        if "hook" not in state:
            if rank() != 0:
                state["hook"] = None
            else:
                hook, channel, builder = rank0_tables(self, cfg)
                started = {"stop": channel.start(builder)} if start else {}
                state.update(hook=hook, channel=channel, builder=builder, **started)
        if state["hook"] is not None:
            state["hook"].after(self, scheduler_output)
        return out
    execute_model.state = state  # type: ignore[attr-defined]
    return execute_model


def _logits_runner(execute: Callable[..., Any], cfg: Mapping[str, Any], capturing: Callable[[], bool] | None = None,
                   rank: Callable[[], int] = _tp_rank, start: bool = True) -> Callable[..., Any]:
    """Model Runner V2's ``execute_model``, on rank 0 with its sampler wrapped (`boundary_logits.SamplerHook`) from the
    first step that schedules a token outside a capture and a dummy run, before that step runs: the engine's own
    sampler runs at startup are never taken. The builder answers the boundary commitment's channel on a thread of its
    own (``start``)."""
    from verity_vllm.pipeline import boundary_logits as BL

    state: dict[str, Any] = {}
    if capturing is None:
        import torch

        capturing = torch.cuda.is_current_stream_capturing

    def execute_model(self: Any, scheduler_output: Any, *args: Any, **kwargs: Any) -> Any:
        if "hook" not in state and not kwargs.get("dummy_run") and getattr(self, "kv_caches", None) and not capturing() \
                and int(getattr(scheduler_output, "total_num_scheduled_tokens", 0) or 0):
            if rank() != 0:
                state["hook"] = None
            else:
                lc, public = cfg["boundary_rows"]["logits"], _public(cfg)
                hook = BL.SamplerHook.install(self, capturing)
                builder = BL.Builder(hook.logits, BL.Kept.of(lc, *public))
                channel = BL.Channel.of(lc, *public)
                started = {"stop": channel.start(builder)} if start else {}
                state.update(hook=hook, channel=channel, builder=builder, **started)
        return execute(self, scheduler_output, *args, **kwargs)
    execute_model.state = state  # type: ignore[attr-defined]
    return execute_model


def _kept(cfg: Mapping[str, Any], name: str) -> Path:
    """Where the server keeps its file ``name``, which holds request values: ``private``/server/``name``, on the node and
    never under ``out``. Refused where the configuration names no ``private``."""
    if not cfg.get("private"):
        raise RuntimeError(f"{name} holds request values, kept on the node under the configuration's private "
                           "directory, and it names none (serve_tax.py run --private DIR)")
    return Path(cfg["private"]) / "server" / name


def _lines(path: Path) -> Callable[[dict], None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a")
    lock = threading.Lock()

    def write(rec: dict) -> None:
        with lock:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()
    return write


def _lines_behind(path: Path) -> Callable[[dict], None]:
    """`_lines`, written by a thread of its own: the caller only queues the line."""
    write = _lines(path)
    q: queue.SimpleQueue = queue.SimpleQueue()

    def work() -> None:
        while (rec := q.get()) is not None:
            write(rec)
    t = threading.Thread(target=work, name="servetax-lines", daemon=True)
    t.start()
    atexit.register(lambda: (q.put(None), t.join()))
    return q.put


def step_outputs_hook(trace: Any, sink: Callable[[dict], None], active: Callable[[], bool]) -> Callable[[Any], Any]:
    """A wrapper of the scheduler's ``update_from_output``, outside the step trace's (which forgets the step's index): while
    ``active()``, each step's sampled tokens and logprob bits (`boundary.step_outputs`) to ``sink`` under the trace's
    index of the step."""
    import boundary as B

    def update_from_output(orig):
        def wrapped(so, mro, *a, **kw):
            step = trace._pending.get(id(so))
            outs = orig(so, mro, *a, **kw)
            if step is not None and active():
                sink({"step": step, "out": B.step_outputs(outs)})
            return outs
        return wrapped
    return update_from_output


def edges_of(core: Any, cfg: Mapping[str, Any], clock: Callable[[], float] = time.monotonic) -> Any:
    """The engine core's `boundary.Edges` under ``cfg``: due every ``every_s`` seconds of a load's serving
    (`boundary.every`), or ``edges_s`` after the first request whose id holds ``edge_tag`` (`boundary.at_times`), each
    taking the boundary state as module `boundary` reads it, its record and files written as the module's docstring says.
    With the uniprocess executor the engine core takes every part itself (`local_take`); with a tensor-parallel one, each
    rank takes its own where it lies (`ranks_take`). Either hashes the KV pool once here, at the engine's first step, so
    that the hash kernels are built before the first edge and its pause is only the edge's."""
    import boundary as B
    from verity_vllm.engine.hooks import Hooks
    from verity_vllm.engine.step_trace import StepTrace

    sched = core.scheduler
    trace = next((x for x in getattr(sched, "_verity_servetax", ()) if isinstance(x, StepTrace)), None)
    if trace is None:
        raise RuntimeError("the edges need the step trace (record) on the scheduler")
    at = None if cfg.get("every_s") else [float(x) for x in cfg["edges_s"]]
    due, start = B.every(float(cfg["every_s"]), clock) if at is None else B.at_times(at, clock)
    tag = cfg.get("edge_tag")
    load: list[str | None] = [None]
    hooks = Hooks(tag="serve-tax-edges")

    def add_request(orig):
        def wrapped(request, *a, **kw):
            if tag is None or tag in request.request_id:
                load[0] = edge_load(release_key(request.request_id))
                start(load[0])
            return orig(request, *a, **kw)
        return wrapped

    hooks.wrap(sched, "add_request", add_request)
    local = hasattr(core.model_executor, "driver_worker")
    take = (local_take if local else ranks_take)(core, cfg, trace, hooks, at, load, clock)
    return B.Edges(core, due, take, clock)


def local_take(core: Any, cfg: Mapping[str, Any], trace: Any, hooks: Any, at: list[float] | None, load: list,
               clock: Callable[[], float]) -> Callable[[Any, dict], None]:
    """`edges_of`'s take for the uniprocess executor: the KV pool copied to a pinned host buffer allocated here, once, and
    hashed, and the engine core's state with the runner's rows, written off the loop; at the edges ``save_kv`` names,
    the pool's bytes too, and from the first of them to the last edge each step's outputs (fixed times only)."""
    import pickle

    import numpy as np
    import torch

    import boundary as B

    out = Path(cfg["out"])
    d = _kept(cfg, "edges")
    d.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    sched, _kvm, pool, runner = B.parts(core)
    kv = B.KvPool(runner.kv_caches, len(pool.blocks))
    host = kv.host() if cfg.get("kv_copy", "all") not in (False, "none") else None
    save_kv = set(int(k) for k in cfg.get("save_kv", (0,)))
    kv_dir = Path(cfg.get("kv_dir") or d)
    kv_dir.mkdir(parents=True, exist_ok=True)
    kv.salted(B.draw_salts(kv_dir / B.SALTS, kv.salt_rows()))
    record = _lines(out / f"edges.{pid}.jsonl")
    t = clock()
    kv.take()
    record({"hash_build_s": clock() - t})
    busy = B.Busy(lambda: torch.cuda.Event(enable_timing=True), first=trace.scheduled) if cfg.get("busy", True) else None
    runner._verity_busy = busy
    active = [False]
    last = {"step": trace.scheduled, "resumed_t": None}
    writer: list[threading.Thread | None] = [None]
    hooks.wrap(sched, "update_from_output", step_outputs_hook(trace, _lines_behind(_kept(cfg, f"edges/outputs.{pid}.jsonl")),
                                                              lambda: active[0]))

    def take(e: B.Edges, info: dict) -> None:
        k = info["edge"]
        t0 = clock()
        torch.cuda.synchronize()
        t1 = clock()
        st = B.capture(core)
        st["next_step"], st["kv_layout"] = trace.scheduled, kv.layout()
        t2 = clock()
        dumped = B.dump_core(core) if cfg.get("dump", True) else None
        t3 = clock()
        if writer[0] is not None:
            writer[0].join()
        t4 = clock()
        kvr = kv.take(host)
        t5 = clock()
        fp = kvr.pop("fingerprint")
        kvr["copied_bytes"] = kvr["bytes"] if host is not None else 0
        st["kv"] = kvr
        busy_s = busy_steps = busy_steps_s = None
        if busy is not None:
            busy.reap(wait=True)
            busy_s, busy_steps = busy.total(last["step"], trace.scheduled)
            busy_steps_s = [round(x, 7) for x in busy.steps(last["step"], trace.scheduled)]
        rec = {"edge": k, "load": load[0], "next_step": trace.scheduled, "at_s": at[k] if at else None,
               "drained_unix": time.time() - (clock() - info["drained_t"]),
               "drain_s": info["drained_t"] - info["due_t"], "drain_calls": info["drain_calls"], "sync_s": t1 - t0,
               "state_s": t2 - t1, "dump_s": t3 - t2, "write_wait_s": t4 - t3, "kv_s": t5 - t4,
               "pause_s": t5 - info["drained_t"], "pause_production_s": (t5 - info["drained_t"]) - (t3 - t2) - (t4 - t3),
               "requests": len(sched.requests), "running": len(sched.running), "waiting": len(sched.waiting),
               "sizes": B.sizes(st), "kv": {k: v for k, v in kvr.items() if k not in ("root", "tables")}, "since_last": {"from_step": last["step"], "busy_s": busy_s,
                                                              "busy_steps": busy_steps, "busy_steps_s": busy_steps_s,
                                                              "wall_s": (info["drained_t"] - last["resumed_t"])
                                                              if last["resumed_t"] is not None else None},
               "skipped": st["skipped"], "runner_skipped": st["runner"]["skipped"]}
        record(rec)
        last["step"], last["resumed_t"] = trace.scheduled, clock()
        active[0] = bool(at and save_kv) and min(save_kv) <= k < len(at) - 1

        def write() -> None:
            t = time.monotonic()
            with open(kv_dir / f"edge-{k}.state.pkl", "wb") as f:
                pickle.dump(st, f, protocol=pickle.HIGHEST_PROTOCOL)
            if dumped is not None:
                (d / f"edge-{k}.dump.json").write_text(json.dumps(dumped))
            if fp is not None:
                np.save(d / f"edge-{k}.fp.npy", fp)
            got = {"edge": k, "state_write_s": time.monotonic() - t}
            if host is not None and k in save_kv:
                t = time.monotonic()
                path = kv_dir / f"edge-{k}.kv"
                got |= {"kv_file": str(path), "kv_write_bytes": B.write_host(host, str(path)), "kv_write_s": time.monotonic() - t}
            record(got)
        writer[0] = threading.Thread(target=write, name=f"edge-{k}-write")
        writer[0].start()
    return take


def ranks_take(core: Any, cfg: Mapping[str, Any], trace: Any, hooks: Any, at: list[float] | None, load: list,
               clock: Callable[[], float], record: Callable[[dict], None] | None = None) -> Callable[[Any, dict], None]:
    """`edges_of`'s take for a tensor-parallel executor, whose ranks the engine core reaches only through
    ``collective_rpc``: the engine core's state taken here, and on every rank its KV pool hashed under the pool's salts,
    drawn here once into ``kv_dir`` and read by every rank, so that ranks holding the same bytes give the same root
    (`boundary.rank_salted`, `boundary.rank_take`), copied to host
    memory on the ranks ``kv_copy`` names (`boundary.KV_COPY`), and its runner rows and generators taken. Each part is
    kept where it was taken until the next edge replaces it; nothing is written but the edge's record, and the record's
    pause runs to the engine core's next step."""
    import boundary as B

    if cfg.get("save_kv"):
        raise RuntimeError("the edges of a tensor-parallel engine keep their KV bytes in host memory: no save_kv")
    sched = core.scheduler
    pool = sched.kv_cache_manager.block_pool
    rpc = core.model_executor.collective_rpc
    record = record or _lines_behind(Path(cfg["out"]) / f"edges.{os.getpid()}.jsonl")
    t = clock()
    init = rpc(B.rank_pool, args=(len(pool.blocks), cfg.get("kv_copy", "all")))
    rows = [r.pop("salt_rows") for r in init]
    if any(x != rows[0] for x in rows):
        raise RuntimeError(f"the ranks' pools hash different rows, so no salt file serves them all: {rows}")
    kv_dir = Path(cfg.get("kv_dir") or _kept(cfg, "edges"))
    salts = B.draw_salts(kv_dir / B.SALTS, rows[0])
    built = rpc(B.rank_salted, args=(str(salts),))
    record({"hash_build_s": clock() - t, "ranks": init, "build_s": max(r["build_s"] for r in built)})
    pool_bytes = sum(r["bytes"] for r in init)
    kept: dict[str, Any] = {}

    def take(e: B.Edges, info: dict) -> None:
        k = info["edge"]
        t0 = clock()
        kept["state"] = B.capture(core, runner=False)
        kept["state"]["next_step"] = trace.scheduled
        t1 = clock()
        ranks = sorted(rpc(B.rank_take), key=lambda r: r["rank"])
        t2 = clock()
        roots = {r.pop("root") for r in ranks}
        copied = [r["copy_ms"] for r in ranks if r["copy_ms"] is not None]
        rec = {"edge": k, "load": load[0], "next_step": trace.scheduled, "at_s": at[k] if at else None,
               "drained_unix": time.time() - (clock() - info["drained_t"]),
               "drain_s": info["drained_t"] - info["due_t"], "drain_calls": info["drain_calls"],
               "state_s": t1 - t0, "kv_s": t2 - t1,
               "requests": len(sched.requests), "running": len(sched.running), "waiting": len(sched.waiting),
               "kv": {"roots_equal": len(roots) == 1, "bytes": pool_bytes,
                      "copied_bytes": sum(r["copied_bytes"] for r in ranks),
                      "hash_kernel_ms": max(r["hash_kernel_ms"] for r in ranks), "copy_ms": max(copied, default=None),
                      "rank_kv_s": max(r["kv_s"] for r in ranks), "runner_s": max(r["runner_s"] for r in ranks)},
               "state_requests_bytes": len(kept["state"]["requests"]), "ranks": ranks}
        rec["pause_s"] = clock() - info["drained_t"]
        record(rec)
    return take


def _edge_step(orig: Callable[[Any], Any], cfg: Mapping[str, Any]) -> Callable[[Any], Any]:
    """`EngineCore.step_with_batch_queue` through the engine core's `boundary.Edges`, made at its first step (after startup,
    when its KV cache exists)."""
    def step_with_batch_queue(self: Any) -> Any:
        e = getattr(self, "_verity_edges", None)
        if e is None:
            e = self._verity_edges = edges_of(self, cfg)
        return e.step(orig)
    return step_with_batch_queue


def install(sched: Any, cfg: Mapping[str, Any]) -> list[Any]:
    """The changes ``cfg`` names on one scheduler, innermost first: the step trace, then the served ids, each request's
    hold to its length and the idle reset, the tokens' commit and the boundary commitment."""
    from verity_vllm.engine.hooks import Hooks
    from verity_vllm.engine.step_trace import StepTrace

    out = Path(cfg["out"])
    pid = os.getpid()
    done: list[Any] = []
    modes = RecordModes(Path(cfg["record_modes"]), _lines(out / f"record_modes.{pid}.jsonl")) if cfg.get("record_modes") else None
    if cfg.get("record"):
        path = _kept(cfg, f"step_trace.{pid}.jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        trace = StepTrace(path, clock=time.time, writer=True, keep=False).install(sched)
        if modes is not None:
            modes.trace(trace)
        done.append(trace)
    hooks = Hooks(tag="serve-tax")
    if cfg.get("ids"):
        ids = ServedIds(_lines_behind(_kept(cfg, f"ids.{pid}.jsonl")))
        if modes is not None:
            modes.ids(ids, _kept(cfg, f"ids.{pid}.jsonl"))

        def keep_prompt(orig):
            def wrapped(request, *a, **kw):
                ids.prompt(request)
                return orig(request, *a, **kw)
            return wrapped

        def keep_sampled(orig):
            def wrapped(so, mro, *a, **kw):
                outs = orig(so, mro, *a, **kw)
                ids.sampled(outs)
                return outs
            return wrapped

        def drop_aborted(orig):
            def wrapped(request_ids, finished_status, *a, **kw):
                gone = orig(request_ids, finished_status, *a, **kw)
                ids.dropped(gone)
                return gone
            return wrapped

        hooks.wrap(sched, "add_request", keep_prompt)
        hooks.wrap(sched, "update_from_output", keep_sampled)
        hooks.wrap(sched, "finish_requests", drop_aborted)
        done.append(ids)
    if cfg.get("to_length"):
        def held(orig):
            def wrapped(request, *a, **kw):
                to_length(request)
                return orig(request, *a, **kw)
            return wrapped

        hooks.wrap(sched, "add_request", held)
    if cfg.get("idle_reset"):
        idle = IdleReset(sched, _lines(out / f"prefix_resets.{pid}.jsonl"))

        def fresh(orig):
            def wrapped(request, *a, **kw):
                idle.arrive()
                return orig(request, *a, **kw)
            return wrapped

        def stepped(orig):
            def wrapped(*a, **kw):
                outs = orig(*a, **kw)
                idle.step()
                return outs
            return wrapped

        hooks.wrap(sched, "add_request", fresh)
        hooks.wrap(sched, "update_from_output", stepped)
        done.append(idle)
    if cfg.get("tokens"):
        tc = TokenCommit(float(cfg.get("window_s", 600)), _lines(out / f"tokens.{pid}.jsonl"))

        def add_request(orig):
            def wrapped(request, *a, **kw):
                tc.prompt(request)
                return orig(request, *a, **kw)
            return wrapped

        def update_from_output(orig):
            def wrapped(so, mro, *a, **kw):
                outs = orig(so, mro, *a, **kw)
                tc.sampled(outs)
                return outs
            return wrapped

        def schedule(orig):
            def wrapped(*a, **kw):
                tc.tick()
                return orig(*a, **kw)
            return wrapped

        hooks.wrap(sched, "add_request", add_request)
        hooks.wrap(sched, "update_from_output", update_from_output)
        hooks.wrap(sched, "schedule", schedule)
        atexit.register(tc.stop)
        done.append(tc)
    if cfg.get("boundary_rows"):
        from verity_vllm.pipeline.boundary_windows import BoundaryWindows

        sink = _lines(out / f"boundary.{pid}.jsonl")
        kept = Path(cfg["private"]) if cfg.get("private") else out
        done.append(BoundaryWindows.of(cfg["boundary_rows"], kept / "boundary", sink, public=_public(cfg))
                    .install(sched, hooks))
    done.append(hooks)
    return done


def _init(init: Callable[..., None], cfg: Mapping[str, Any]) -> Callable[..., None]:
    def __init__(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self._verity_servetax = install(self, cfg)
    return __init__


def _autotune_file(module: Any, environ: Mapping[str, str]) -> None:
    """Every config hash of vLLM's autotune file (``module``, its `flashinfer_autotune_cache`) the empty name, so that
    the file is ``autotune_configs.json`` of `AUTOTUNE_ENV`'s directory. The hash, not the resolver, is replaced:
    the warmups bind the resolver by name when they are imported, and it reads the hash from its module."""
    if not environ.get(AUTOTUNE_ENV):
        raise RuntimeError(f"{ENV}: autotune names the file in {AUTOTUNE_ENV}'s directory, and it is unset")
    module.flashinfer_autotune_cache_hash = lambda runner: ""


def register() -> None:
    """Install `config`'s changes on every V1 scheduler this process builds. Idempotent."""
    cfg = config()
    if cfg is None or _PLUGIN:
        return
    from verity_vllm.engine.hooks import Hooks
    from vllm.v1.core.sched.scheduler import Scheduler

    if cfg.get("autotune"):
        from vllm.model_executor.warmup import flashinfer_autotune_cache

        _autotune_file(flashinfer_autotune_cache, os.environ)
    hooks = Hooks(tag="serve-tax")
    hooks.wrap(Scheduler, "__init__", lambda init: _init(init, cfg))
    if (cfg.get("boundary_rows") or {}).get("tables"):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        hooks.wrap(GPUModelRunner, "initialize_kv_cache", lambda initialize: _tables_guard(initialize, cfg))
        hooks.wrap(GPUModelRunner, "execute_model", lambda execute: _tables_runner(execute, cfg))
    if (cfg.get("boundary_rows") or {}).get("logits"):
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        hooks.wrap(GPUModelRunner, "execute_model", lambda execute: _logits_runner(execute, cfg))
    if cfg.get("edges_s") or cfg.get("every_s"):
        import boundary as B
        from vllm.v1.engine.core import EngineCore
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        hooks.wrap(EngineCore, "step_with_batch_queue", lambda orig: _edge_step(orig, cfg))
        if cfg.get("busy", True):
            B.busy_runner(GPUModelRunner, lambda r: getattr(r, "_verity_busy", None))
    _PLUGIN.append(hooks)
