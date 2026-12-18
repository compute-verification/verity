"""The scheduler's step trace: what vLLM V1's in-process scheduler decided at every executed step, as data.

A served run's batches, positions, chunked prefills, preemptions, cache hits and finishes are decided by the scheduler while
serving, so nothing declared before the run predicts them.  `StepTrace` records them from the in-process engine core
(``VLLM_ENABLE_V1_MULTIPROCESSING=0``, `engine.env`), through `engine.hooks`, without changing what the engine does:

- ``scheduler.add_request``: a request's arrival, its prompt length and sampling parameters, and the step it arrived before.
  Where the scheduler's last schedule scheduled nothing (every request it held was held back, as a request at its token
  limit is until its last step's output is back, or it held none), the arrival also says after how many such empty
  schedules it came (``after_empty``). Under async scheduling the engine processes the step in flight after an empty
  schedule, so such a request is first scheduled once that step has finished its requests and cached their last blocks;
  put back before the empty schedule, it is scheduled while that step is in flight, and one whose prompt goes on from a
  request that step finished hits a block less;
- ``scheduler.schedule``: the step's index among the steps that schedule tokens (an empty schedule runs no forward);
- ``scheduler.update_from_output(scheduler_output, model_runner_output)``: the step's rows in the model runner's order
  (``model_runner_output.req_ids``: the order the step's tokens are laid out in, Model Runner V2's ``sort_batch_req_ids``), each
  row's first position (``num_computed_tokens`` before the step) and length (``num_scheduled_tokens``), the requests first scheduled
  or resumed this step and the prefix-cache tokens a new request starts from, the requests preempted, the tokens each request
  emitted, the tokens the step's sample kept for a request that finishes at the step or emitted other than them (``kept``:
  a request that finishes inside the tokens the step verified, and one whose rows ran after it finished; counted before
  vLLM's update, which cuts a finishing request's tokens at its finish in the runner's own list), and the requests that
  finished with their reason;
- ``scheduler.finish_requests``: a finish from outside the scheduler (an abort, a stop string the frontend matched).

Under async scheduling the scheduler schedules step s+1 before step s's output is processed; a step's record is still keyed by
the schedule that made it, so rows that compute a token of a request that finished at the step before are recorded as run.

The trace is one JSON document per line (`SCHEMA`): a ``header`` (the scheduler's configuration), then ``arrive``, ``step`` and
``finish`` records in the order they happened, and on a server whose Commit runs in windows, each window's ``open`` and ``close``
(`StepTrace.window`), and on one that takes boundaries between its steps, each ``boundary`` (`StepTrace.boundary`), each
``reset`` of its prefix cache (`StepTrace.reset`) and, where the trace ends before the engine does, its ``close``
(`StepTrace.close`).  An epoch's trace is written as two files (`split`): the advice, which holds no request value, and
the request values beside it, keyed by request and by step; `joined` reads the two as one.  `load` reads it back.  `verity_vllm.pipeline.advice` turns a trace and the run's Commit record into the compiler's advice.
"""
from __future__ import annotations

import atexit
import json
import threading
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from pathlib import Path
from typing import IO, Any

from verity_vllm.recorder import handle, scheduler_step
from verity_vllm.recorder.runner_step import Rank

__all__ = ["SCHEMA", "SERVED", "StepTrace", "join", "joined", "load", "parse", "record_line", "sampled_counts",
           "sampling_kinds", "scheduler_config", "split", "step_geometry", "step_record", "steps"]

#: `records.schema_ids.STEP_TRACE_SCHEMA`'s string, written here: suites outside the adapter list the files this module
#: imports one by one (`benchmarks/network_traces` and `benchmarks/serve_tax`, their `[tool.verity.tests] inputs`)
SCHEMA = "verity-vllm/step-trace/v1"
#: the trace's file in a `verity-vllm serve-openai` run, beside the committer's step_trace.jsonl
SERVED = "advice_trace.jsonl"
#: `FinishReason` (vllm/v1/engine/__init__.py) by value
FINISH = {0: "stop", 1: "length", 2: "abort", 3: "error", 4: "repetition"}
#: the sampling parameters a request carries into the engine core, as `SamplingParams` names them
SAMPLING = ("temperature", "top_p", "top_k", "min_p", "seed", "max_tokens", "min_tokens", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "stop_token_ids", "stop", "ignore_eos", "logit_bias", "n")
#: the speculative decoding an engine is built with, as vLLM's ``SpeculativeConfig`` names it: the settings that decide which
#: draft tokens a step verifies, which it accepts and which prefix-cache blocks a request hits. The draft model's path is the
#: engine's own, so it is left out. A name the engine's vLLM does not have is skipped: the lookahead block hashes, the
#: draft head's quantization and FLy's acceptance are later vLLM's.
SPECULATIVE = ("method", "num_speculative_tokens", "num_speculative_tokens_per_batch_size", "draft_sample_method",
               "rejection_sample_method", "synthetic_acceptance_rates", "index_share_for_mtp_iteration", "parallel_drafting",
               "disable_padded_drafter_batch", "disable_eagle_block_drop", "use_local_argmax_reduction",
               "enable_adaptive_verification", "disable_lookahead_block_hashes", "draft_lm_head_quantization",
               "fly_window_size", "fly_entropy_threshold", "fly_entropy_top_k")
#: an ``arrive`` record's fields that are request values: its prompt ids, its sampling parameters and its end token
ARRIVE_VALUES = ("prompt", "sampling", "eos_token_id")
#: the sampling parameters that leave a request's outputs out of what its next token is selected from, by their default
PENALTIES = (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0))
#: how often a trace's writer thread writes the records handed it when no `drain` asks sooner: the engine thread hands
#: it a record without waking it
WRITE_EVERY_S = 0.05
#: a step's clock reading where the trace has no clock
_UNTIMED = object()


#: ``json.dumps(rec, separators=(",", ":"))`` without its check for cycles: a record is a tree made for it
_ENCODE = json.JSONEncoder(separators=(",", ":"), check_circular=False).encode


def record_line(rec: dict[str, Any]) -> str:
    """``rec`` as the trace's file holds it: one compact JSON document and its newline."""
    return _ENCODE(rec) + "\n"


def sampling_kinds(sampling: dict[str, Any]) -> tuple[str, ...]:
    """A request's sampling parameters (an ``arrive`` record's) as the sampler routes them: ``greedy``, ``seeded`` or
    ``random``, then each filter and extra it applies (``top_k``, ``top_p``, ``min_p``, ``penalties``)."""
    kinds = ["greedy" if float(sampling.get("temperature") or 0.0) < 1e-5 else
             "seeded" if sampling.get("seed") is not None else "random"]
    if kinds[0] != "greedy":
        kinds += [k for k, on in (("top_k", int(sampling.get("top_k") or 0) > 0),
                                  ("top_p", float(sampling.get("top_p") or 1.0) < 1.0),
                                  ("min_p", float(sampling.get("min_p") or 0.0) > 0.0)) if on]
    if any(float(sampling.get(name) or default) != default for name, default in PENALTIES):
        kinds.append("penalties")
    return tuple(kinds)


def _two_files() -> tuple[str, str]:
    """The formats of a trace written as two files (`StepTrace`'s ``values``, `split`): the one its advice's header
    names as ``advice``, and the one the request values' header carries. Read where a trace is split or joined, so a
    suite that reads this module for a one-file trace reads no more files for them."""
    from verity_vllm.base.schema_ids import EPOCH_ADVICE_SCHEMA, EPOCH_VALUES_SCHEMA

    return EPOCH_ADVICE_SCHEMA, EPOCH_VALUES_SCHEMA


def split(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """``rec`` as a trace written as two files holds it: its advice record, and its record of request values, None
    where it holds none. An ``arrive``'s values are its `ARRIVE_VALUES`, and its advice states its sampling as the
    kinds the sampler routes it by (``kinds``, `sampling_kinds`); a ``step``'s are the ids each request emitted
    (``tokens``) and the stop string or token each finished at (``stop_reason``), as an outside ``finish``'s is. A
    record of values is keyed as its advice record is: by request, or by step. `join` makes ``rec`` again."""
    kind = rec["kind"]
    if kind == "header":
        advice_schema, values_schema = _two_files()
        return {**rec, "advice": advice_schema}, {"kind": "header", "schema": values_schema}
    if kind == "arrive":
        advice = {k: v for k, v in rec.items() if k not in ARRIVE_VALUES}
        advice["kinds"] = list(sampling_kinds(rec["sampling"]))
        return advice, {"kind": kind, "request": rec["request"], **{k: rec[k] for k in ARRIVE_VALUES if k in rec}}
    if kind == "step":
        finished = rec["finished"]
        advice = {k: v for k, v in rec.items() if k != "tokens"}
        advice["finished"] = {rid: {k: v for k, v in f.items() if k != "stop_reason"} for rid, f in finished.items()}
        values = {"kind": kind, "step": rec["step"], "stop_reason": {rid: f.get("stop_reason") for rid, f in finished.items()}}
        if "tokens" in rec:
            values["tokens"] = rec["tokens"]
        return advice, values
    if kind == "finish":
        return ({k: v for k, v in rec.items() if k != "stop_reason"},
                {"kind": kind, "request": rec["request"], "stop_reason": rec.get("stop_reason")})
    return rec, None


def join(advice: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """The record `split` made ``advice`` and ``values`` of, refused where they are not one record's."""
    kind = advice["kind"]
    key = "step" if kind == "step" else "request"
    if values.get("kind") != kind or values.get(key) != advice.get(key):
        raise ValueError(f"the request values' record {values.get('kind')} {values.get(key)!r} is not the advice's "
                         f"{kind} {advice.get(key)!r}'s: the two files are not one trace's")
    if kind == "arrive":
        out = {k: v for k, v in advice.items() if k != "kinds"}
        out.update({k: values[k] for k in ARRIVE_VALUES if k in values})
        return out
    if kind == "step":
        stops = values["stop_reason"]
        out = {**advice, "finished": {rid: {**f, "stop_reason": stops.get(rid)} for rid, f in advice["finished"].items()}}
        if "tokens" in values:
            out["tokens"] = values["tokens"]
        return out
    return {**advice, "stop_reason": values["stop_reason"]}


def joined(advice: Iterable[dict[str, Any]], values: Iterable[dict[str, Any]] | None) -> Iterator[dict[str, Any]]:
    """The records of a trace written as two files (`split`), each advice record with its request values: those of
    ``values``, in the same order; where ``values`` is None, a trace written as one file, whose records hold their
    values. Refused where an advice record's values are not (yet) in ``values``."""
    advice_schema, values_schema = _two_files()
    if values is None:
        for rec in advice:
            if rec["kind"] == "header" and rec.get("advice") == advice_schema:
                raise LookupError("the advice is written apart from its request values, and they are absent")
            yield rec
        return
    them = iter(values)
    for rec in advice:
        if rec["kind"] == "header":
            if (v := next(them, None)) is None or v.get("schema") != values_schema:
                raise LookupError(f"the request values do not open with a {values_schema} header")
            yield rec
        elif rec["kind"] in ("arrive", "step", "finish"):
            if (v := next(them, None)) is None:
                raise LookupError(f"the request values of the advice's {rec['kind']} record are not written yet")
            yield join(rec, v)
        else:
            yield rec


def _same(rid: str) -> str:
    return rid


def _plain(v: Any) -> Any:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_plain(x) for x in (sorted(v) if isinstance(v, (set, frozenset)) else v)]
    return repr(v)


def scheduler_config(sched: Any) -> dict[str, Any]:
    """What of the scheduler's configuration decides its schedules (``max_model_len`` the scheduler's own where its
    scheduler config no longer holds it, as in vLLM 0.11 on), and what an engine at vLLM's defaults does not have: the
    KV cache's format where it is not ``auto`` (``kv_cache_dtype``, as the engine's arguments name it), and under
    speculative decoding its ``speculative`` settings (`SPECULATIVE`, those that are set): an engine built with them
    as its ``kv_cache_dtype`` and ``speculative_config`` stores, drafts and accepts as this one does. Where the launch
    left the context limit to vLLM (``max_model_len`` -1, the command line's ``auto``), ``max_model_len_auto`` says so:
    vLLM then builds the model at the checkpoint's own limit and fits ``max_model_len`` to the KV pool afterwards, so
    an engine launched at the fitted number is built at another length than this one."""
    sc = getattr(sched, "scheduler_config", None)
    cc: Any = getattr(sched, "cache_config", None)
    pick = lambda o, names: {n: _plain(getattr(o, n)) for n in names if o is not None and hasattr(o, n)}   # noqa: E731
    out = {"scheduler": type(sched).__name__,
           **pick(sc, ("max_num_batched_tokens", "max_num_seqs", "max_model_len", "enable_chunked_prefill", "long_prefill_token_threshold",
                       "max_num_partial_prefills", "policy", "async_scheduling")),
           **pick(cc, ("block_size", "enable_prefix_caching", "num_gpu_blocks"))}
    mc = getattr(getattr(sched, "vllm_config", None), "model_config", None)
    if "max_model_len" not in out:
        n = getattr(sched, "max_model_len", None) or getattr(mc, "max_model_len", None)
        if n is not None:
            out["max_model_len"] = int(n)
    if getattr(mc, "original_max_model_len", None) == -1:
        out["max_model_len_auto"] = True
    if getattr(cc, "cache_dtype", "auto") != "auto":
        out["kv_cache_dtype"] = _plain(cc.cache_dtype)
    spec = getattr(getattr(sched, "vllm_config", None), "speculative_config", None)
    if spec is not None:
        out["speculative"] = {n: v for n, v in pick(spec, SPECULATIVE).items() if v is not None}
    return out


def sampled_counts(mro: Any) -> list[int]:
    """How many tokens a step's sample kept for each of the model runner's requests, in the runner's order.  Read before
    vLLM's ``update_from_output``: it cuts a finishing request's tokens at its finish in this very list."""
    return list(map(len, getattr(mro, "sampled_token_ids", None) or ()))


def step_geometry(so: Any, preempted: Collection[str] = ()) -> tuple[dict[str, int], list[str], list[str], dict[str, int]]:
    """From a `SchedulerOutput`: each scheduled request's first position this step, the requests first scheduled, those resumed
    from preemption, and the prefix-cache tokens each new request starts from (`num_computed_tokens` of a new request > 0).
    A vLLM whose scheduler sends a resumed request again in full names it among the new requests and nowhere as resumed
    (0.34): it is resumed where ``preempted``, the requests preempted and not scheduled since, holds it."""
    start, new, resumed, hits, (ids, computed) = _geometry(so, preempted)
    start.update(zip(ids, map(int, computed)))
    return start, new, resumed, hits


def _geometry(so: Any, preempted: Collection[str]) -> tuple[dict[str, int], list[str], list[str], dict[str, int],
                                                             tuple[tuple[str, ...], tuple[Any, ...]]]:
    """`step_geometry`, with the first positions of the requests it schedules again left out of the first and copied in
    the last: their ids and their computed counts, as the scheduler output holds them."""
    start: dict[str, int] = {}
    new: list[str] = []
    resumed: list[str] = []
    hits: dict[str, int] = {}
    for r in getattr(so, "scheduled_new_reqs", None) or ():
        start[r.req_id] = int(r.num_computed_tokens)
        if r.req_id in preempted:
            resumed.append(r.req_id)
            continue
        new.append(r.req_id)
        if int(r.num_computed_tokens):
            hits[r.req_id] = int(r.num_computed_tokens)
    cached = getattr(so, "scheduled_cached_reqs", None)
    if cached is None:
        return start, new, sorted(resumed), hits, ((), ())
    ids, computed = cached.req_ids, cached.num_computed_tokens
    if len(computed) < len(ids):
        raise IndexError(f"the scheduler output's cached requests hold {len(ids)} ids and {len(computed)} computed counts")
    resumed += getattr(cached, "resumed_req_ids", None) or ()
    return start, new, sorted(resumed), hits, (tuple(ids), tuple(computed))


def step_record(seen: tuple[Any, ...], t: Any = _UNTIMED) -> dict[str, Any]:
    """The ``step`` record of what `StepTrace._record_step` copied of a step, and ``t``, its clock reading, where given."""
    (step, total, nst, rids, index, start, (again, computed), sampled, name, new, resumed, hits, preempted, emitted, finished,
     keep_ids, flat, tokens) = seen
    start.update(zip(again, map(int, computed)))
    runner = [r for r in rids if nst.get(r)]
    order = "runner" if len(runner) == len(nst) and len(set(runner)) == len(runner) else "scheduler"
    ids = runner if order == "runner" else list(nst)
    kept: dict[str, int] = {}
    if sampled:
        if index is None:
            index = {r: i for i, r in enumerate(rids)}
        most = len(sampled)
        for r, n in nst.items():
            if n and (i := index.get(r)) is not None and i < most:
                e = r if name is None else name[r]
                if (k := sampled[i]) != emitted.get(e, 0) or e in finished:
                    kept[e] = k
    rec = {"kind": "step", "step": step, "T": total, "order": order,
           "rows": [[r if name is None else name[r], start.get(r), int(nst[r])] for r in ids],
           "new": new, "resumed": resumed, "cache_hit": hits, "preempted": preempted, "emitted": emitted}
    if kept:
        rec["kept"] = kept
    rec["finished"] = finished
    if keep_ids:
        if tokens is None:
            tokens, at = {}, 0
            for rid, n in emitted.items():
                tokens[rid] = list(map(int, flat[at:at + n]))
                at += n
        rec["tokens"] = tokens
    if t is not _UNTIMED:
        rec["t"] = t
    return rec


class StepTrace:
    """The step trace of one in-process engine, installed with `install` and written as it happens to `path` (one line a record,
    flushed at every step unless a writer writes it) and, unless ``keep`` is false, kept in `records`: a server's trace keeps
    none, or its garbage collector walks every record of its lifetime.  `uninstall` puts the scheduler back.  ``writer``: the
    file is encoded and written by a thread of its own, in the same order and bytes, so the engine thread never waits on its
    disk (a sealer's writes can hold an append there for hundreds of ms); the engine thread copies what a step's record reads,
    and the writer makes the record from the copies and writes and flushes what it holds every `WRITE_EVERY_S`; `drain` waits
    until a reader of the file sees every record so far, and a failed write, or a record the writer cannot encode, is raised
    on the engine thread at its next record.  ``ids``: each ``arrive`` also holds the request's prompt
    ids (``prompt``) and each ``step`` the ids each request emitted in it (``tokens``), which are request values.
    ``values``: the trace is written as two files (`split`), the advice at ``path`` and the request values at
    ``values``, by the writer thread where there is one; `records` keeps each record whole.
    ``timer``: `spent` adds up the seconds, by it, that making the arrive and step records took on the engine's thread,
    and the trace's ``close`` holds them (``recorded_s``)."""

    def __init__(self, path: str | Path | None = None, *, request_id: Callable[[str], str] | None = None,
                 clock: Callable[[], float] | None = None, writer: bool = False, keep: bool = True, ids: bool = False,
                 timer: Callable[[], float] | None = None, values: str | Path | None = None) -> None:
        self.timer, self.spent = timer, 0.0
        self.path = Path(path) if path is not None else None
        self.values = Path(values) if values is not None else None
        self.ids = ids
        self.request_id = request_id or _same
        self.clock = clock                      # when given, each arrive and step record carries its reading `t`
        self.keep = keep
        self.records: list[dict[str, Any]] = []
        self._removals: list[scheduler_step.Removal] = []   # one for each install
        self.scheduled = 0                      # steps scheduled with tokens so far: the index the next such step gets
        self.empty = 0                          # schedules that scheduled nothing since the last such step
        self.executed = 0
        self._pending: dict[int, int] = {}      # id(SchedulerOutput) -> its step
        self._preempted: set[str] = set()       # the requests preempted and not scheduled since
        self._fh: IO[str] | None = None
        self._vfh: IO[str] | None = None
        self.sched: Any = None
        self.writer = writer
        self._lines: deque | None = None        # the writer thread's: (record, flush), a drain's Event, None to stop
        self._wake = threading.Event()          # set by a drain and by `uninstall`: the writer writes at once
        self._thread: threading.Thread | None = None
        self._failed: OSError | TypeError | ValueError | None = None
        self.closed = False

    def _emit(self, rec: dict[str, Any]) -> None:
        if self.closed:
            return
        if self.clock is not None and rec["kind"] in ("arrive", "step"):
            rec["t"] = self.clock()
        self._out(rec, rec["kind"] in ("step", "header", "window", "boundary", "close"))

    def _emit_step(self, seen: tuple[Any, ...]) -> None:
        """A step's record from what `_record_step` copied of it (`step_record`): made here where the trace keeps its records
        or writes its own file, and on the writer thread otherwise."""
        if self.closed:
            return
        t = self.clock() if self.clock is not None else _UNTIMED
        if self.keep or self._lines is None:
            self._out(step_record(seen, t), True)
            return
        if self._failed is not None:
            raise self._failed
        self._lines.append(((seen, t), True))

    def _out(self, rec: dict[str, Any], flush: bool) -> None:
        if self.keep:
            self.records.append(rec)
        if self._fh is None:
            return
        if (lines := self._lines) is None:
            if self._vfh is None:
                self._fh.write(record_line(rec))
            else:
                advice: list[str] = []
                values: list[str] = []
                self._lines_of(rec, advice, values)
                self._write_split(advice, values, self._fh, self._vfh)
            if flush:
                self._flush()
            return
        if self._failed is not None:
            raise self._failed
        lines.append((rec, flush))

    def _flush(self) -> None:
        if self._vfh is not None:
            self._vfh.flush()
        if self._fh is not None:
            self._fh.flush()

    @staticmethod
    def _lines_of(rec: dict[str, Any], advice: list[str], values: list[str]) -> None:
        """``rec``'s lines in a trace written as two files (`split`), appended to the two files' lists."""
        a, v = split(rec)
        line = record_line(a)
        if v is not None:
            values.append(record_line(v))
        advice.append(line)

    @staticmethod
    def _write_split(advice: list[str], values: list[str], fh: IO[str], vfh: IO[str]) -> None:
        """The two files' lines, the values' first: a reader that sees an advice record finds its values once both
        are flushed."""
        vfh.write("".join(values))
        fh.write("".join(advice))

    def _write(self) -> None:
        """The writer thread: every `WRITE_EVERY_S`, or at once when a drain or `uninstall` wakes it, the lines of the records
        handed it so far as `_emit` would write them, in one write, flushed where one of them would be, and then each drain's
        event among them set. After a failed write, or a record it cannot encode, it writes nothing more, but still sets
        every drain's event."""
        lines, fh, vfh, wake = self._lines, self._fh, self._vfh, self._wake
        assert lines is not None and fh is not None     # `install` sets both before it starts this thread, and
        stop = False                                    # `uninstall` joins it before it clears them
        while not stop:
            wake.wait(WRITE_EVERY_S)
            wake.clear()
            out: list[str] = []
            vout: list[str] = []
            flush = False
            done: list[threading.Event] = []
            unencoded: TypeError | ValueError | None = None
            while lines:
                item = lines.popleft()
                if item is None:
                    stop = True
                    break
                if isinstance(item, threading.Event):
                    done.append(item)
                    flush = True
                    continue
                rec, f = item
                flush = flush or f
                if self._failed is None and unencoded is None:
                    try:
                        made = step_record(*rec) if isinstance(rec, tuple) else rec
                        if vfh is None:
                            out.append(made if isinstance(made, str) else record_line(made))
                        else:
                            self._lines_of(made, out, vout)
                    except (TypeError, ValueError) as e:
                        unencoded = e
            if self._failed is None and (out or flush):
                try:
                    if vfh is None:
                        fh.write("".join(out))
                    else:
                        self._write_split(out, vout, fh, vfh)
                    if flush:
                        if vfh is not None:
                            vfh.flush()
                        fh.flush()
                except (OSError, ValueError) as e:
                    self._failed = e
            if self._failed is None and unencoded is not None:
                self._failed = unencoded
            for event in done:
                event.set()

    def drain(self) -> None:
        """Every record so far in the file and flushed, for a reader of it (the writer's lines written first)."""
        if self._lines is None:
            self._flush()
            return
        done = threading.Event()
        self._lines.append(done)
        self._wake.set()
        done.wait()

    def window(self, window: int, event: str) -> None:
        """A Commit window's ``open`` or ``close`` (`pipeline.serve_commit.CommitWindows`): the steps it holds are those scheduled
        from its open's ``before_step`` up to its close's."""
        self._emit({"kind": "window", "window": int(window), "event": event, "before_step": self.scheduled})

    def boundary(self, boundary: int) -> None:
        """Boundary ``boundary`` falls here, between two steps with every request waiting: the steps before it are those
        scheduled before its ``before_step``."""
        self._emit({"kind": "boundary", "boundary": int(boundary), "before_step": self.scheduled,
                    **({"after_empty": self.empty} if self.empty else {})})

    def reset(self) -> None:
        """The scheduler emptied its prefix cache here: a request that arrives from now on hits no block cached before."""
        self._emit({"kind": "reset", "before_step": self.scheduled})

    def close(self) -> None:
        """The trace ends here, before step ``before_step``: its ``close`` is its last record, in the file for a reader of
        it, and what the scheduler does from now on is not recorded."""
        self._emit({"kind": "close", "before_step": self.scheduled, **({"recorded_s": self.spent} if self.timer else {})})
        self.drain()
        self.closed = True

    def _timed(self, record: Callable[..., Any], *a: Any) -> Any:
        if (timer := self.timer) is None:
            return record(*a)
        t = timer()
        out = record(*a)
        self.spent += timer() - t
        return out

    def place(self, step: int, empty: int = 0, preempted: Collection[str] = ()) -> None:
        """Put the trace where another engine's was, for an engine started from that one's state: the next step that
        schedules tokens gets index ``step``, after ``empty`` schedules that scheduled nothing, with ``preempted`` the
        requests preempted and not scheduled since."""
        self.scheduled, self.empty, self._preempted = int(step), int(empty), set(preempted)
        self._pending.clear()

    def install(self, engine: Any) -> StepTrace:
        """Wraps the in-process scheduler of ``engine`` (`handle.scheduler`), or ``engine`` itself where it is the scheduler."""
        sched = self.sched = engine if hasattr(engine, "update_from_output") else handle.scheduler(engine)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a")
            if self.values is not None:
                self._vfh = self.values.open("a")
            if self.writer:
                self._lines = deque()
                self._wake.clear()
                self._thread = threading.Thread(target=self._write, name="step-trace-writer", daemon=True)
                self._thread.start()
                atexit.register(self.drain)             # a server that exits without `uninstall`: its file still whole
        self._emit({"kind": "header", "schema": SCHEMA, "config": scheduler_config(sched)})
        self._removals.append(scheduler_step.add(sched, _Observes(self, sched)))
        return self

    def _record_step(self, step: int, so: Any, mro: Any, outs: Any, sampled: Sequence[int]) -> None:
        """Copies what the step's record reads of what vLLM goes on to change (the scheduler output's and the runner output's
        lists and dicts, each output's token ids), keeps the trace's own state, and hands the copies to `_emit_step`."""
        nst = getattr(so, "num_scheduled_tokens", None) or {}
        start, new, resumed, hits, again = _geometry(so, self._preempted)
        preempted = getattr(so, "preempted_req_ids", None)
        if resumed or preempted:
            self._preempted = (self._preempted - set(resumed)) | set(preempted or ())
        ext = self.request_id
        name = None if ext is _same else {r: ext(r) for r in nst}      # a request's external id, looked up once a step
        emitted: dict[str, int] = {}
        finished: dict[str, dict[str, Any]] = {}
        flat: list[Any] = []                    # the token ids of the outputs that emitted any, in their order
        with_ids = 0
        keep_ids = self.ids
        for eco in (outs or {}).values():
            for o in getattr(eco, "outputs", None) or ():
                rid = o.request_id
                if name is not None:
                    rid = name[rid] if rid in name else ext(rid)
                if new_ids := o.new_token_ids:
                    emitted[rid] = len(new_ids)
                    if keep_ids:
                        flat += new_ids
                        with_ids += 1
                if o.finish_reason is not None:
                    finished[rid] = {"reason": FINISH.get(int(o.finish_reason), str(o.finish_reason)), "stop_reason": _plain(o.stop_reason)}
        tokens: dict[str, list[int]] | None = None
        if keep_ids and with_ids != len(emitted):           # a request two outputs name: `flat` does not say which ids are whose
            tokens = {}
            for eco in (outs or {}).values():
                for o in getattr(eco, "outputs", None) or ():
                    if o.new_token_ids:
                        tokens[ext(o.request_id)] = list(map(int, o.new_token_ids))
        index = getattr(mro, "req_id_to_index", None)
        self._emit_step((step, int(so.total_num_scheduled_tokens), dict(nst), tuple(getattr(mro, "req_ids", None) or ()),
                         dict(index) if index else None, start, again, sampled, name, [ext(r) for r in new], [ext(r) for r in resumed],
                         {ext(r): k for r, k in hits.items()}, sorted(ext(r) for r in set(preempted)) if preempted else [],
                         emitted, finished, keep_ids, flat, tokens))
        self.executed += 1

    def uninstall(self) -> None:
        scheduler_step.remove(*self._removals)  # refused with the trace still on, wherever it is on
        self._removals.clear()
        if self._lines is not None:
            self._lines.append(None)
            self._wake.set()
            thread = self._thread
            assert thread is not None                       # `install` sets it with `_lines`
            thread.join()
            self._lines = self._thread = None
            atexit.unregister(self.drain)
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._vfh is not None:
            self._vfh.close()
            self._vfh = None


class _Observes(scheduler_step.Part):
    """A step trace's part on one scheduler (`scheduler_step`): each of the scheduler's four calls is recorded once vLLM's method
    has returned, inside an engine class's admission and every part that plans or commits."""

    rank = Rank.OBSERVE

    def __init__(self, trace: StepTrace, sched: Any) -> None:
        self.trace, self.sched = trace, sched

    def around_add_request(self, call: Callable[..., Any], request: Any, *a: Any, **kw: Any) -> Any:
        me = self.trace
        fresh = request.request_id not in self.sched.requests
        after = {"after_empty": me.empty} if me.empty else {}
        out = call(request, *a, **kw)
        sp = getattr(request, "sampling_params", None)
        if fresh:
            me._timed(lambda: me._emit({
                "kind": "arrive", "request": me.request_id(request.request_id), "before_step": me.scheduled, **after,
                "prompt_len": int(getattr(request, "num_prompt_tokens", 0) or len(request.prompt_token_ids or ())),
                "eos_token_id": _plain(getattr(request, "eos_token_id", None)),
                "sampling": {n: _plain(getattr(sp, n)) for n in SAMPLING if sp is not None and hasattr(sp, n)},
                **({"prompt": list(map(int, request.prompt_token_ids or ()))} if me.ids else {})}))
        return out

    def around_schedule(self, call: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        me = self.trace
        so = call(*a, **kw)
        if int(getattr(so, "total_num_scheduled_tokens", 0) or 0) > 0:
            me._pending[id(so)] = me.scheduled
            me.scheduled += 1
            me.empty = 0
        else:
            me.empty += 1
        return so

    def around_update_from_output(self, call: Callable[..., Any], scheduler_output: Any, model_runner_output: Any,
                                  *a: Any, **kw: Any) -> Any:
        me = self.trace
        sampled = me._timed(sampled_counts, model_runner_output) if id(scheduler_output) in me._pending else []
        outs = call(scheduler_output, model_runner_output, *a, **kw)
        step = me._pending.pop(id(scheduler_output), None)
        if step is not None:
            me._timed(me._record_step, step, scheduler_output, model_runner_output, outs, sampled)
        return outs

    def around_finish_requests(self, call: Callable[..., Any], request_ids: Any, finished_status: Any, *a: Any, **kw: Any) -> Any:
        me = self.trace
        done = call(request_ids, finished_status, *a, **kw)
        for r in done or ():
            me._preempted.discard(r.request_id)
            reason = getattr(r, "get_finished_reason", lambda: None)()
            me._emit({"kind": "finish", "request": me.request_id(r.request_id), "after_step": me.scheduled - 1,
                      "reason": FINISH.get(int(reason), str(reason)) if reason is not None else str(finished_status),
                      "stop_reason": _plain(getattr(r, "stop_reason", None)), "outside": True})
        return done


def load(path: str | Path) -> list[dict[str, Any]]:
    """A step trace's records, refused unless it opens with a `SCHEMA` header."""
    return parse(Path(path).read_text().splitlines(), path)


def parse(lines: Iterable[str | bytes], path: str | Path) -> list[dict[str, Any]]:
    """The records of the step trace ``path`` whose lines are ``lines``, refused unless it opens with a `SCHEMA`
    header."""
    recs = [json.loads(line) for line in lines if line.strip()]
    if not recs or recs[0].get("kind") != "header" or recs[0].get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} step trace (its first record is {recs[0] if recs else None!r})")
    return recs


def steps(recs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trace's step records in step order, refused unless the steps are 0..S-1 each once."""
    out = sorted((r for r in recs if r["kind"] == "step"), key=lambda r: r["step"])
    if [r["step"] for r in out] != list(range(len(out))):
        raise ValueError(f"the trace's steps are {[r['step'] for r in out][:12]}…, not 0..{len(out) - 1} each once")
    return out
