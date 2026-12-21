"""The scheduler's events as advice records, written as serving runs, and the request values beside them."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from .. import advice
from ..advice import Arrive, Boundary, Close, Device, Finish, Header, Span, Step
from ..configuration import Configuration, Mode
from ..errors import Refused
from ..store import Layout, emitted_pairs
from . import arming, placement

if TYPE_CHECKING:
    from .api import Arrival, StepFacts, VllmApi


def versions(configuration: Configuration, api: VllmApi) -> Mapping[str, str]:
    """The installed vLLM's commit and the installed version of each distribution of ``configuration``'s build. vLLM
    reports a short commit, so ``vllm`` is the configuration's full commit where that extends it."""
    commit = api.commit()
    out = {"vllm": configuration.build.vllm if configuration.build.vllm.startswith(commit) else commit}
    for library in configuration.build.libraries:
        try:
            out[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            out[library] = "none"
    return out


def rank_facts(worker: Any, serving: arming.Serving) -> tuple[int, Device, tuple[str, ...]]:
    """In a worker, through the executor's ``collective_rpc``: its rank, its GPU and ``serving``'s pins in force in its
    process."""
    placement.observe(worker, "record")
    return serving.api.rank(worker), serving.api.device(worker), arming.armed(serving)


def header(configuration: Configuration, core: Any, environ: Mapping[str, str], built: Mapping[str, str],
           serving: arming.Serving) -> Header:
    """The header of engine core ``core`` serving in this process: its build (``built``, `versions`), devices,
    settings and environment as vLLM, the workers and ``environ`` report them, and ``serving``'s pins its workers
    have armed."""
    api = serving.api
    ranks = sorted(api.ranks(core, rank_facts, serving))
    armed = set.intersection(*(set(r[2]) for r in ranks))
    served = api.serving_settings(core)
    return Header(
        configuration=configuration.name,
        vllm=built["vllm"],
        libraries={k: v for k, v in built.items() if k != "vllm"},
        devices=tuple(r[1] for r in ranks),
        mode=_mode(environ),
        kv_cache_dtype=served.kv_format,
        drafting=served.drafting,
        capture_sizes=served.capture_sizes,
        engine=served.engine,
        environment={k: environ[k] for k in sorted({*configuration.environment, *arming.VARIABLES}) if k in environ},
        pins=tuple(p.name for p in serving.pins if p.name in armed))


def _mode(environ: Mapping[str, str]) -> Mode:
    value = environ.get(arming.BATCH_INVARIANT, "0")
    if value not in ("0", "1"):
        raise Refused("setting-mismatch", f"{arming.BATCH_INVARIANT}={value!r}: the header states 0 or 1")
    return Mode.BATCH_INVARIANT if value == "1" else Mode.DEFAULT


@dataclass(slots=True)
class _Pending:
    step: int
    scheduled: Mapping[str, int]
    shifts: dict[str, int] = field(default_factory=dict)


class Trace:
    """One epoch of scheduler ``scheduler``: its advice written to ``out`` a line a record from ``first``, the header,
    and its request values to the files ``layout`` names. It numbers requests in order of arrival and steps in order of
    schedule (a schedule of no tokens is no step); each method returns its record. An arrival or finish made while a
    step is in flight is written once that step's record is, so the records are in step order. What it writes reaches
    the files at each boundary and at the close."""

    def __init__(self, scheduler: Any, layout: Layout, out: BinaryIO, first: Header) -> None:
        self.scheduler, self.layout, self.out = scheduler, layout, out
        self.scheduled = 0
        self.written = 0                        # the steps whose record is written
        self.held: list[tuple[int, Arrive | Finish]] = []     # a record and the steps written before it
        self.updating = False
        self.closed = False
        self.requests: dict[str, int] = {}
        self.pending: dict[int, _Pending] = {}
        self._emitted: dict[int, BinaryIO] = {}
        for d in (layout.prompt(0), layout.emitted(0), layout.sampling(0)):
            d.parent.mkdir(parents=True)
        self._write(first)

    def arrive(self, a: Arrival) -> Arrive:
        """Request ``a`` joins before the next step, with every token it holds as its prompt: a request carried into
        the epoch from the one before brings its outputs so far."""
        record = Arrive(request=len(self.requests), before_step=self.scheduled, prompt_tokens=len(a.tokens),
                        sampling=a.sampling, seed=a.seed, salted=a.cache_salt is not None)
        self.requests[a.request_id] = record.request
        if a.cache_salt is not None:
            self.layout.write_cache_salt(record.request, a.cache_salt)
        self.layout.write_prompt(record.request, a.tokens)
        self.layout.write_sampling(record.request, a.temperature, a.top_k, a.top_p, a.min_p)
        self._emitted[record.request] = open(self.layout.emitted(record.request), "ab")
        return self._after(record.before_step, record)

    def schedule(self, key: int, scheduled: Mapping[str, int]) -> None:
        """The scheduler scheduled the next step, which `ran` names by ``key``."""
        self.pending[key] = _Pending(self.scheduled, scheduled)
        self.scheduled += 1

    def ran(self, key: int, facts: StepFacts) -> int:
        """Step ``key`` ran as ``facts`` say: a step scheduled while it was in flight counted every draft token it
        verifies as accepted, and starts as many positions before the scheduler's count as were not."""
        current = self.pending.pop(key)
        for later in self.pending.values():
            for r, drafts in facts.drafts.items():
                if facts.sampled.get(r):
                    later.shifts[r] = later.shifts.get(r, 0) + drafts - (facts.sampled[r] - 1)
        self.step(current.step, facts, current.shifts)
        return current.step

    def step(self, step: int, facts: StepFacts, shifts: Mapping[str, int]) -> Step:
        """Step ``step``: its spans in the model runner's order, each starting ``shifts`` positions before the
        scheduler's count; a span that verifies drafts accepted all it sampled but one; its launch size the one the
        runner reports. Refused ``advice-malformed`` where the runner's rows are not the scheduled requests,
        ``setting-mismatch`` where it reports no launch size or ran a CUDA graph that pads the requests too."""
        scheduled = facts.scheduled
        order = [r for r in facts.rows if r in scheduled]
        if len(order) != len(scheduled) or set(order) != set(scheduled):
            raise Refused("advice-malformed", f"step {step}: the model runner's rows {order[:4]} are not the "
                                              f"{len(scheduled)} requests scheduled")
        if missing := [r for r in order if r not in facts.start]:
            raise Refused("advice-malformed", f"step {step}: no first position for request {missing[0]}")
        start = {r: s - shifts.get(r, 0) for r, s in facts.start.items()}
        if facts.launch_tokens is None:
            raise Refused("setting-mismatch", f"step {step}: the model runner reports no launch size (cudagraph_metrics)")
        if facts.full_graph is not None:
            raise Refused("setting-mismatch", f"step {step} ran a {facts.full_graph} CUDA graph")
        sampled = facts.sampled
        record = self._write(Step(
            step=step, spans=tuple(Span(request=self.requests[r], start=start[r], length=scheduled[r]) for r in order),
            cached={self.requests[r]: start[r] for r in order if r in facts.first and start[r]},
            preempted=tuple(self.requests[r] for r in facts.preempted),
            launch_tokens=facts.launch_tokens,
            accepted={self.requests[r]: sampled[r] - 1 for r in order if facts.drafts.get(r) and sampled.get(r)}))
        self.written = step + 1
        ready = [r for k, r in self.held if k <= self.written]
        self.held = [(k, r) for k, r in self.held if k > self.written]
        for held in ready:
            self._write(held)
        return record

    def emit(self, step: int, request: str, tokens: Iterable[int]) -> None:
        """vLLM's request ``request`` emitted ``tokens`` at step ``step``."""
        self._emitted[self.requests[request]].write(emitted_pairs(step, tokens))

    def finish(self, request: str, after_step: int, reason: Literal["stop", "length", "abort"] | None) -> Finish:
        """vLLM's request ``request`` finished after step ``after_step`` for ``reason``, None for one the advice
        does not state."""
        if reason is None or after_step < 0:
            raise Refused("advice-malformed", f"request {request} finished for reason {reason} after step {after_step}")
        number = self.requests[request]
        self._emitted.pop(number).close()
        # An accepted draft may finish generation while another verification is in flight.
        # Close emissions immediately, but replay still needs this request for that launch.
        for pending in self.pending.values():
            if pending.scheduled.get(request, 0) > 0:
                after_step = max(after_step, pending.step)
        return self._after(after_step + 1, Finish(request=number, after_step=after_step, reason=reason))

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

    def _after(self, steps: int, record: Arrive | Finish) -> Any:
        if self.written >= steps:
            return self._write(record)
        self.held.append((steps, record))
        return record

    def _write(self, record: Any) -> Any:
        if self.held and isinstance(record, Boundary | Close):
            raise Refused("advice-malformed", f"a {type(record).__name__.lower()} while step {self.written} is in flight")
        self.out.write(advice.write(record))
        return record
