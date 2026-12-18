"""The scheduler's events as advice records, written as serving runs, and the request values beside them."""

from __future__ import annotations

import importlib.metadata
import struct
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from .. import advice
from ..advice import Arrive, Boundary, Close, Device, Finish, Header, Span, Step
from ..configuration import Configuration, Drafting, Mode
from ..errors import Refused
from ..pins import Pin
from ..store import Layout
from . import pins
from .hooks import HookSite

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


def rank_facts(worker: Any, api: VllmApi, build: str, named: Sequence[Pin], sites: Sequence[HookSite]) \
        -> tuple[int, str, int, int, int, tuple[str, ...], str | None]:
    """In a worker, through the executor's ``collective_rpc``: its rank, its GPU's name, capability and SM count, the
    pins of ``named`` in force in its process and the canonical top-k selectors armed there (`pins.selectors`)."""
    return (api.rank(worker), *api.device(worker), pins.armed(build, named, sites), pins.selectors())


def header(configuration: Configuration, core: Any, environ: Mapping[str, str], built: Mapping[str, str],
           api: VllmApi, named: Sequence[Pin], sites: Sequence[HookSite]) -> Header:
    """The header of engine core ``core`` serving in this process: its build (``built``, `versions`), devices,
    settings and environment as vLLM, the workers and ``environ`` report them, and the pins of ``named`` and canonical
    top-k selectors its workers have armed. Refused ``build-mismatch`` where the ranks armed different selectors."""
    ranks = sorted(api.ranks(core, rank_facts, api, configuration.build.vllm, named, sites))
    armed = set.intersection(*(set(r[5]) for r in ranks))
    selectors = {r[6] for r in ranks}
    if len(selectors) > 1:
        raise Refused("build-mismatch", f"the ranks armed the canonical top-k selectors of sources "
                                        f"{', '.join(sorted(map(str, selectors)))}")
    served = api.served(core)
    if served.drafting is not None and served.drafting[0] != "mtp":
        raise Refused("setting-mismatch", f"drafting by {served.drafting[0]}: the advice states only mtp")
    return Header(
        configuration=configuration.name,
        vllm=built["vllm"],
        libraries={k: v for k, v in built.items() if k != "vllm"},
        devices=tuple(Device(name=name, capability=(major, minor), sms=sms) for _, name, major, minor, sms, _, _ in ranks),
        mode=_mode(environ),
        kv_cache_dtype=served.kv_format,
        drafting=None if served.drafting is None else Drafting(method="mtp", tokens=served.drafting[1]),
        capture_sizes=served.capture_sizes,
        engine=served.engine,
        environment={k: environ[k] for k in sorted({*configuration.environment, *pins.VARIABLES}) if k in environ},
        pins=tuple(p.name for p in named if p.name in armed),
        selectors=selectors.pop())


def _mode(environ: Mapping[str, str]) -> Mode:
    value = environ.get(pins.BATCH_INVARIANT, "0")
    if value not in ("0", "1"):
        raise Refused("setting-mismatch", f"{pins.BATCH_INVARIANT}={value!r}: the header states 0 or 1")
    return Mode.BATCH_INVARIANT if value == "1" else Mode.DEFAULT


def words(values: Iterable[int]) -> bytes:
    """``values`` as the store holds them: 32-bit little-endian words."""
    values = list(values)
    return struct.pack(f"<{len(values)}I", *values)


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
        self.pending: dict[int, tuple[int, dict[str, int]]] = {}     # a scheduled step's key -> its step, start shifts
        self._emitted: dict[int, BinaryIO] = {}
        for d in (layout.prompt(0), layout.emitted(0), layout.sampling(0)):
            d.parent.mkdir(parents=True)
        self._write(first)

    def arrive(self, a: Arrival) -> Arrive:
        """Request ``a`` joins before the next step, with every token it holds as its prompt: a request carried into
        the epoch from the one before brings its outputs so far."""
        record = Arrive(request=len(self.requests), before_step=self.scheduled, prompt_tokens=len(a.tokens),
                        sampling=a.sampling, seed=a.seed)
        self.requests[a.request_id] = record.request
        self.layout.prompt(record.request).write_bytes(words(a.tokens))
        self.layout.sampling(record.request).write_bytes(struct.pack("<fiff", a.temperature, a.top_k, a.top_p, a.min_p))
        self._emitted[record.request] = open(self.layout.emitted(record.request), "ab")
        return self._after(record.before_step, record)

    def schedule(self, key: int) -> None:
        """The scheduler scheduled the next step, which `ran` names by ``key``."""
        self.pending[key] = (self.scheduled, {})
        self.scheduled += 1

    def ran(self, key: int, facts: StepFacts) -> int:
        """Step ``key`` ran as ``facts`` say: a step scheduled while it was in flight counted every draft token it
        verifies as accepted, and starts as many positions before the scheduler's count as were not."""
        step, shifts = self.pending.pop(key)
        for _, later in self.pending.values():
            for r, drafts in facts.drafts.items():
                if facts.sampled.get(r):
                    later[r] = later.get(r, 0) + drafts - (facts.sampled[r] - 1)
        self.step(step, facts, shifts)
        return step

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
        self._emitted[self.requests[request]].write(words(x for t in tokens for x in (step, t)))

    def finish(self, request: str, after_step: int, reason: Literal["stop", "length", "abort"] | None) -> Finish:
        """vLLM's request ``request`` finished after step ``after_step`` for ``reason``, None for one the advice
        does not state."""
        if reason is None or after_step < 0:
            raise Refused("advice-malformed", f"request {request} finished for reason {reason} after step {after_step}")
        number = self.requests[request]
        self._emitted.pop(number).close()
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
