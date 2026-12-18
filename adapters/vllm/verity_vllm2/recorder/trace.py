"""The scheduler's events as advice records, written as serving runs, and the request values beside them."""

from __future__ import annotations

import bisect
import importlib
import re
import struct
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from .. import advice
from ..advice import Arrive, Boundary, Close, Device, Finish, Header, Sampling, Span, Step
from ..configuration import Configuration, Drafting, KvFormat, Mode, Setting
from ..errors import Refused
from ..store import Layout
from . import pins

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import Request

# vLLM's `FinishReason` by value; its other reasons are refused
FINISH: Mapping[int, Literal["stop", "length", "abort"]] = {0: "stop", 1: "length", 2: "abort"}
# vLLM samples greedily below this temperature (`_SAMPLING_EPS`)
GREEDY_BELOW = 1e-5
# vLLM's `SamplingParams` fields that change what a step computes, beside the four the store holds, at their defaults
UNRECORDED: Mapping[str, Any] = {
    "n": 1, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "min_tokens": 0,
    "logprobs": None, "prompt_logprobs": None, "logprob_token_ids": None, "structured_outputs": None,
    "logit_bias": None, "allowed_token_ids": None, "bad_words": None, "extra_args": None,
    "thinking_token_budget": None}
_SCHEDULER_ROLES = ("scheduler-add-request", "scheduler-schedule", "scheduler-update-from-output",
                    "scheduler-finish-requests")


def versions(configuration: Configuration) -> Mapping[str, str]:
    """The installed vLLM's commit and each library of ``configuration``'s build as the library reports it. vLLM
    reports a short commit, so ``vllm`` is the configuration's full commit where that extends it."""
    import vllm

    short = re.search(r"\+g([0-9a-f]{7,40})", str(vllm.__version__))
    commit = "" if short is None else short[1]
    out = {"vllm": configuration.build.vllm if commit and configuration.build.vllm.startswith(commit) else commit}
    for library in configuration.build.libraries:
        out[library] = str(importlib.import_module(library).__version__)
    return out


def rank_facts(worker: Any, build: str) -> tuple[int, str, int, int, int, tuple[str, ...]]:
    """In a worker, through the executor's ``collective_rpc``: its rank, its GPU's name, capability and SM count, and
    the pins in force in its process."""
    import torch

    props = torch.cuda.get_device_properties(worker.device)
    return int(worker.rank), str(props.name), int(props.major), int(props.minor), int(props.multi_processor_count), \
        pins.armed(build)


def header(configuration: Configuration, core: EngineCore, environ: Mapping[str, str],
           built: Mapping[str, str]) -> Header:
    """The header of engine core ``core`` serving in this process: its build (``built``, `versions`), devices,
    settings and environment as vLLM, the workers and ``environ`` report them, and the pins its workers have armed."""
    vc = core.vllm_config
    ranks = sorted(core.model_executor.collective_rpc(rank_facts, args=(configuration.build.vllm,)))
    armed = set.intersection(*(set(r[5]) for r in ranks))
    spec = vc.speculative_config
    if spec is not None and spec.method != "mtp":
        raise Refused("setting-mismatch", f"drafting by {spec.method}: the advice states only mtp")
    graphs = vc.compilation_config
    return Header(
        configuration=configuration.name,
        vllm=built["vllm"],
        libraries={k: v for k, v in built.items() if k != "vllm"},
        devices=tuple(Device(name=name, capability=(major, minor), sms=sms) for _, name, major, minor, sms, _ in ranks),
        mode=Mode.BATCH_INVARIANT if environ.get(pins.BATCH_INVARIANT) == "1" else Mode.DEFAULT,
        kv_cache_dtype=_kv_format(vc),
        drafting=None if spec is None else Drafting(method="mtp", tokens=int(spec.num_speculative_tokens)),
        capture_sizes=() if graphs.cudagraph_mode is None or graphs.cudagraph_mode.name == "NONE"
        else tuple(sorted(graphs.cudagraph_capture_sizes)),
        engine=engine_settings(core),
        environment={k: environ[k] for k in sorted({*configuration.environment, *pins.VARIABLES}) if k in environ},
        pins=tuple(p.name for p in pins.PINS if p.name in armed))


def engine_settings(core: EngineCore) -> Mapping[str, Setting]:
    """The engine settings that decide its schedules and its KV layout, which a configuration states."""
    vc = core.vllm_config
    return {"async_scheduling": bool(vc.scheduler_config.async_scheduling),
            "max_num_seqs": int(vc.scheduler_config.max_num_seqs),
            "max_num_batched_tokens": int(vc.scheduler_config.max_num_batched_tokens),
            "block_size": int(vc.cache_config.block_size),
            "enable_prefix_caching": bool(vc.cache_config.enable_prefix_caching)}


def _kv_format(vc: Any) -> KvFormat:
    dtype = str(vc.cache_config.cache_dtype)
    if dtype.startswith("fp8"):
        return "fp8"
    if dtype == "auto" and str(vc.model_config.dtype) == "torch.bfloat16":
        return "bf16"
    raise Refused("setting-mismatch", f"KV cache {dtype} with model dtype {vc.model_config.dtype}")


def words(values: Iterable[int]) -> bytes:
    """``values`` as the store holds them: 32-bit little-endian words."""
    values = list(values)
    return struct.pack(f"<{len(values)}I", *values)


class Trace:
    """One epoch of scheduler ``scheduler``: its advice written to ``out`` a line a record from ``first``, the header,
    and its request values to the files ``layout`` names. It numbers requests in order of arrival and steps in order of
    schedule (a schedule of no tokens is no step); each method writes its record and returns it. What it writes reaches
    the files at each boundary and at the close."""

    def __init__(self, scheduler: Scheduler, layout: Layout, out: BinaryIO, first: Header) -> None:
        self.scheduler, self.layout, self.out = scheduler, layout, out
        self.capture_sizes = first.capture_sizes
        self.drafting = first.drafting is not None
        self.prompts: dict[int, int] = {}
        self.scheduled = 0
        self.closed = False
        self.requests: dict[str, int] = {}
        self.pending: dict[int, tuple[int, dict[str, int]]] = {}     # id(scheduler output) -> its step, start shifts
        self._emitted: dict[int, BinaryIO] = {}
        for d in layout.values[:3]:
            d.mkdir(parents=True)
        self._write(first)

    def arrive(self, request: Request) -> Arrive:
        """Request ``request`` joins before the next step, with every token it holds as its prompt: a request carried
        into the epoch from the one before brings its outputs so far. Refused before it is scheduled:
        ``unseeded-sampling`` for a request that samples without a seed, ``unrecorded-sampling`` for one that sets a
        parameter of `UNRECORDED` away from its default."""
        sp = request.sampling_params
        if sp is None:
            raise Refused("setting-mismatch", f"request {request.request_id} has no sampling parameters")
        if moved := [k for k, v in UNRECORDED.items() if getattr(sp, k) != v]:
            raise Refused("unrecorded-sampling", f"request {request.request_id} sets {', '.join(moved)}")
        tokens = list(map(int, request.all_token_ids))
        record = Arrive(request=len(self.requests), before_step=self.scheduled, prompt_tokens=len(tokens),
                        sampling=Sampling.GREEDY if float(sp.temperature) < GREEDY_BELOW else Sampling.RANDOM,
                        seed=sp.seed)
        self.requests[request.request_id] = record.request
        self.prompts[record.request] = record.prompt_tokens
        self.layout.prompt(record.request).write_bytes(words(tokens))
        self.layout.sampling(record.request).write_bytes(
            struct.pack("<fiff", float(sp.temperature), int(sp.top_k), float(sp.top_p), float(sp.min_p)))
        self._emitted[record.request] = open(self.layout.emitted(record.request), "ab")
        return self._write(record)

    def step(self, step: int, output: SchedulerOutput, runner: ModelRunnerOutput, shifts: Mapping[str, int],
             sampled: Mapping[str, int]) -> Step:
        """Step ``step``, scheduled as ``output`` and run as ``runner``: its spans in the model runner's order, each
        starting ``shifts`` positions before the scheduler's count, which assumed every draft token of a step still in
        flight was accepted; ``sampled`` the tokens each request sampled, of which a span that verifies drafts accepted
        all but one. Refused ``advice-malformed`` where the runner's rows are not the scheduled requests."""
        scheduled = {r: int(n) for r, n in output.num_scheduled_tokens.items() if n}
        order = [r for r in runner.req_ids if r in scheduled]
        if len(order) != len(scheduled) or set(order) != set(scheduled):
            raise Refused("advice-malformed", f"step {step}: the model runner's rows {order[:4]} are not the "
                                              f"{len(scheduled)} requests scheduled")
        start: dict[str, int] = {r.req_id: int(r.num_computed_tokens) for r in output.scheduled_new_reqs}
        cached = output.scheduled_cached_reqs
        start.update(zip(cached.req_ids, map(int, cached.num_computed_tokens)))
        first = {r.req_id for r in output.scheduled_new_reqs} | set(cached.resumed_req_ids)
        if missing := [r for r in order if r not in start]:
            raise Refused("advice-malformed", f"step {step}: no first position for request {missing[0]}")
        start = {r: s - shifts.get(r, 0) for r, s in start.items()}
        total = int(output.total_num_scheduled_tokens)
        at = bisect.bisect_left(self.capture_sizes, total)
        return self._write(Step(
            step=step, spans=tuple(Span(request=self.requests[r], start=start[r], length=scheduled[r]) for r in order),
            cached={self.requests[r]: start[r] for r in order if r in first and start[r]},
            preempted=tuple(self.requests[r] for r in sorted(output.preempted_req_ids or ())),
            launch_tokens=self.capture_sizes[at] if at < len(self.capture_sizes) else total,
            accepted={self.requests[r]: sampled[r] - 1 for r in order
                      if self.drafting and start[r] >= self.prompts[self.requests[r]] and sampled.get(r)}))

    def emit(self, step: int, request: str, tokens: Iterable[int]) -> None:
        """vLLM's request ``request`` emitted ``tokens`` at step ``step``."""
        self._emitted[self.requests[request]].write(words(x for t in tokens for x in (step, t)))

    def finish(self, request: str, after_step: int, reason: int) -> Finish:
        """vLLM's request ``request`` finished after step ``after_step`` for vLLM's `FinishReason` ``reason``."""
        if reason not in FINISH or after_step < 0:
            raise Refused("advice-malformed", f"request {request} finished for reason {reason} after step {after_step}")
        number = self.requests[request]
        self._emitted.pop(number).close()
        return self._write(Finish(request=number, after_step=after_step, reason=FINISH[reason]))

    def boundary(self, boundary: int) -> Boundary:
        """Boundary ``boundary`` falls before the next step: the KV state is copied out, every request waiting."""
        record = self._write(Boundary(boundary=boundary, before_step=self.scheduled))
        self.flush()
        return record

    def close(self) -> Close:
        record = self._write(Close(before_step=self.scheduled))
        self.flush()
        for f in self._emitted.values():
            f.close()
        self.closed = True
        return record

    def flush(self) -> None:
        for f in self._emitted.values():
            f.flush()
        self.out.flush()

    def _write(self, record: Any) -> Any:
        self.out.write(advice.write(record))
        return record


def scheduler_wrappers(current: Callable[[Any], Trace | None]) -> Mapping[str, Callable[[Any], Any]]:
    """The wraps of the scheduler's four calls, by hook role: each records in ``current(scheduler)``, the open epoch's
    trace of that scheduler, and passes through where it is None."""
    def add(original: Any) -> Any:
        def add_request(scheduler: Any, request: Any, *a: Any, **kw: Any) -> Any:
            if (trace := current(scheduler)) is not None and request.request_id not in scheduler.requests:
                trace.arrive(request)
            return original(scheduler, request, *a, **kw)
        return add_request

    def schedule(original: Any) -> Any:
        def schedule(scheduler: Any, *a: Any, **kw: Any) -> Any:
            output = original(scheduler, *a, **kw)
            if (trace := current(scheduler)) is not None and output.total_num_scheduled_tokens > 0:
                trace.pending[id(output)] = (trace.scheduled, {})
                trace.scheduled += 1
            return output
        return schedule

    def update(original: Any) -> Any:
        def update_from_output(scheduler: Any, output: Any, runner: Any, *a: Any, **kw: Any) -> Any:
            trace = current(scheduler)
            if trace is None or id(output) not in trace.pending:
                return original(scheduler, output, runner, *a, **kw)
            # read before vLLM's update, which cuts a finishing request's tokens in this list
            sampled = {r: len(t) for r, t in zip(runner.req_ids, runner.sampled_token_ids or ())}
            outputs = original(scheduler, output, runner, *a, **kw)
            step, shifts = trace.pending.pop(id(output))
            for _, later in trace.pending.values():
                for r, drafts in (output.scheduled_spec_decode_tokens or {}).items():
                    if sampled.get(r):
                        later[r] = later.get(r, 0) + len(drafts) - (sampled[r] - 1)
            trace.step(step, output, runner, shifts, sampled)
            finished = []
            for client in (outputs or {}).values():
                for o in client.outputs:
                    trace.emit(step, o.request_id, map(int, o.new_token_ids))
                    if o.finish_reason is not None:
                        finished.append((o.request_id, int(o.finish_reason)))
            for r, reason in finished:
                trace.finish(r, step, reason)
            return outputs
        return update_from_output

    def finish(original: Any) -> Any:
        def finish_requests(scheduler: Any, request_ids: Any, finished_status: Any, *a: Any, **kw: Any) -> Any:
            done = original(scheduler, request_ids, finished_status, *a, **kw)
            if (trace := current(scheduler)) is not None:
                for r in done or ():
                    trace.finish(r.request_id, trace.scheduled - 1, int(r.get_finished_reason()))
            return done
        return finish_requests

    return dict(zip(_SCHEDULER_ROLES, (add, schedule, update, finish)))
