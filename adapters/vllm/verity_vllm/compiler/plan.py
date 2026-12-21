"""One step's advice to the ordered launches each rank's engine must make: the one prediction the circuit and the
replay both read. What each pass computes is data (`compiler.programs`); this is its interpreter."""

from __future__ import annotations

import struct
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Protocol

from ..advice import Arrive, Sampling, Span, Step
from ..configuration import Configuration
from ..errors import Refused
from ..kernels.dispatch import Choice, OperationKey, NoKernel
from ..kernels.kernel import (Advice, Argument, Call, Columns, Kernel, Launch, Operand, Parameter, Place, Rows, Invocation,
                              Wired, ZeroPad, layouts, pins, shifted)
from ..model.describe import Describer, Model
from ..model.weights import F32_BLOCKS, Region, ScaleLayout, BlockRegions, parameter, regions
from ..pins import Pin


@dataclass(frozen=True, kw_only=True)
class CallId:
    """Call ``call`` of launch ``launch`` of rank ``rank``'s plan of step ``step``: a call's identity in its epoch."""

    step: int
    rank: int
    launch: int
    call: int


@dataclass(frozen=True, kw_only=True)
class Slice:
    """Rows ``start`` to ``stop`` of a value, a row being one token's or one position's; ``stop`` is exclusive."""

    start: int
    stop: int


@dataclass(frozen=True, kw_only=True)
class Output:
    """Output port ``port`` of call ``call``, whole or its ``rows`` and ``columns``; the call may be another rank's or
    an earlier step's."""

    call: CallId
    port: str
    rows: Slice | None
    columns: Columns | None


@dataclass(frozen=True, kw_only=True)
class Weights:
    """The registered weights' region named ``region`` (`model.weights.Region.name`), whole or its ``rows`` (a
    table's, such as the rotary table's rows at the positions read)."""

    region: str
    rows: Slice | None


@dataclass(frozen=True, kw_only=True)
class Tokens:
    """Prompt positions ``rows`` of request ``request``: a certified input."""

    request: int
    rows: Slice


@dataclass(frozen=True, kw_only=True)
class Carried:
    """Positions ``rows`` of request ``request``'s cache ``cache`` at layer ``layer`` (None for state of the request's
    own) on rank ``rank``, as the KV state copied out at the replay block's boundary holds them."""

    cache: str
    rank: int
    layer: int | None
    request: int
    rows: Slice


def f32_bits(x: float) -> int:
    """``x`` rounded to f32, as its bits."""
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


@dataclass(frozen=True, kw_only=True)
class Constant:
    """A value the advice fixes (positions, slot indices, padding): ``words`` of ``bits`` bits each."""

    words: tuple[int, ...]
    bits: int


@dataclass(frozen=True, kw_only=True)
class Advised:
    """``rows`` rows no operation computed: advice at the reading port's row width. Without a ``choice``, what the
    engine left there (a launch's padding), read where it is stored; with one, rows the engine keeps nowhere, which hold
    its canonical choice."""

    rows: int
    choice: Advice | None = None


Source = Output | Weights | Tokens | Carried | Constant | Advised | ZeroPad
"""Where one piece of an input port's value comes from."""


@dataclass(frozen=True, kw_only=True)
class Planned:
    """One launch of the plan: the kernel's ``launch``, each launch its arguments name counted in the step, made for
    ``operation`` (a fused run's joined by ``+``) at ``layer`` (None outside the layers), and ``sources[i]`` where each
    input port of its call ``i`` comes from, the pieces concatenated by rows in order."""

    launch: Launch
    operation: str
    layer: int | None
    sources: tuple[Mapping[str, tuple[Source, ...]], ...]


@dataclass(frozen=True, kw_only=True)
class StepPlan:
    """Step ``step``'s launches, ``launches[rank]`` in the order that rank's engine makes them, in replay block
    ``replay_block``; ``emits[request]`` are the target's tokens at that request's logits rows, of which the step emits
    the first ``accepted`` + 1. The circuit emits rank zero's copy. Replay also checks each other rank's
    independently planned sampler outputs in rank order (``replicas``)."""

    step: int
    replay_block: int
    launches: tuple[tuple[Planned, ...], ...]
    emits: Mapping[int, tuple[Output, ...]]
    replicas: tuple[Mapping[int, tuple[Output, ...]], ...] = ()

    @property
    def rank_outputs(self) -> tuple[Mapping[int, tuple[Output, ...]], ...]:
        return (self.emits, *self.replicas)


@dataclass(frozen=True, kw_only=True)
class Carry:
    """What one step leaves the next: ``tokens[(rank, request)][position]`` each generated input token, and
    ``caches[(rank, layer, cache, request)][position]`` each cache row written since the replay block began; a cache
    row not held here is `Carried`. `sampled_through` is the last target token position per request, excluding drafts."""

    tokens: Mapping[tuple[int, int], Mapping[int, Source]]
    caches: Mapping[tuple[int, int | None, str, int], Mapping[int, Source]]
    sampled_through: Mapping[int, int] = field(default_factory=lambda: MappingProxyType({}))


EMPTY = Carry(tokens=MappingProxyType({}), caches=MappingProxyType({}))

POSITION_BITS = 64
LENGTH_BITS = 32


# The programs' vocabulary: operations on named values of a pass, in vLLM's order.

@dataclass(frozen=True, kw_only=True)
class Read:
    """The pass's value ``key``, or its ``columns``; with ``prefix``, at each row's request's rows of the launch up to
    the row (the keys a causal row of a step's new tokens attends to) rather than at the row. A ``carried``
    value reaches the pass through a copy outside its launches, so replay compares the producer and reader by value."""

    key: str
    columns: Columns | None
    prefix: bool = False
    carried: bool = False


@dataclass(frozen=True, kw_only=True)
class Gathered:
    """The value ``key`` of every rank, in rank order."""

    key: str


@dataclass(frozen=True, kw_only=True)
class Cache:
    """The cache ``name`` of the operation's layer, or of the request where the operation has none: read, every
    position of each row's request up to the row's; written, the rows'."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Op:
    """One operation of a pass at vLLM's module ``module``: the kernel of the dispatch row its run of operations
    matches computes it, reading each operand from ``reads`` and binding each output operand it names to ``writes``."""

    operation: str
    module: str
    format: str
    features: tuple[int, int]
    layer: int | None
    reads: Mapping[str, Read | Gathered | Cache]
    writes: Mapping[str, str | Cache]


Program = Callable[[Model, "Pass"], list[Op]]
"""What one pass, layer or block computes, as operations."""


@dataclass(frozen=True, kw_only=True)
class BlockKind:
    """A kind of layer block, by its `Block.kind`: its blocks as config.json states them, the operations it computes and
    its regions."""

    describe: Describer
    program: Program
    regions: BlockRegions


@dataclass(frozen=True, kw_only=True)
class Pass:
    """What a program is planned at: ``configuration``'s pass ``draft_pass`` (0 for the target's) at decoder layer
    ``layer`` (None outside the layers, the draft layer at ``len(model.layers)``), launched at ``launch_tokens`` tokens;
    its head ``verifies`` drafts or samples at ``sampling``; the programs it runs are ``programs``' and its blocks'."""

    programs: Mapping[str, Program]
    blocks: Mapping[str, BlockKind]
    configuration: Configuration
    layer: int | None
    draft_pass: int
    launch_tokens: int
    verifies: bool
    sampling: str

    def program(self, name: str) -> Program:
        """Refused ``program-missing`` where ``programs`` has none of ``name``."""
        found = self.programs.get(name) or (self.blocks[name].program if name in self.blocks else None)
        if found is None:
            raise Refused("program-missing", f"the plan has no program {name!r}")
        return found


class Drafter(Protocol):
    """A drafting method (`Drafting.method`): the passes after the target's that draft the step's next tokens."""

    def passes(self, model: Model, at: Pass) -> list[list[Op]]:
        """Each draft pass's operations and its head's, at the configuration of ``at``: what serving resolves first."""
        ...

    def draft(self, rank: RankPlanner, at: Pass, rows: Sequence[LaunchRow], requests: Mapping[int, Arrive],
              target: Mapping[str, PassValue], cont: Mapping[int, tuple[int, int]],
              tokens: dict[tuple[int, int], dict[int, Source]]) -> None:
        """Plans the draft passes on ``rank`` after the target pass ``at`` over ``rows``, which left ``target``, each
        request continuing from the row and position ``cont`` names; each drafted token goes into ``tokens``."""
        ...


@dataclass(frozen=True, kw_only=True)
class Dispatch:
    """One configuration resolved: its model at each rank, its architecture's rows in its mode by run of keys, the
    programs its passes run, its drafter (None without drafting) and its block kinds."""

    configuration: Configuration
    models: tuple[Model, ...]
    kernels: Mapping[tuple[OperationKey, ...], Kernel | NoKernel]
    programs: Mapping[str, Program]
    drafter: Drafter | None
    blocks: Mapping[str, BlockKind]

    @classmethod
    def resolve(cls, configuration: Configuration, models: Sequence[Model], *, choices: Sequence[Choice],
           programs: Mapping[str, Program], drafters: Mapping[str, Drafter], blocks: Mapping[str, BlockKind]) -> Dispatch:
        """The registries of an `Extensions` resolved for ``configuration``. Refused ``program-missing`` for a drafting
        method no drafter is, and ``kernel-missing``, naming every operation or run without a kernel, unless every run of
        operations the programs give the model has one."""
        arch, mode = configuration.card.arch, configuration.mode
        drafter = None
        if configuration.drafting is not None:
            drafter = drafters.get(configuration.drafting.method)
            if drafter is None:
                raise Refused("program-missing", f"drafting by {configuration.drafting.method!r}, which no drafter is")
        d = cls(configuration=configuration, models=tuple(models), programs=programs, drafter=drafter, blocks=blocks,
                kernels={c.ops: c.kernel for c in choices if (c.architecture, c.mode) == (arch, mode)})
        missing = [k.detail for _, k in d.runs(d.models[0]) if isinstance(k, Refused)]
        if missing:
            raise Refused("kernel-missing", "; ".join(dict.fromkeys(missing)))
        return d

    def runs(self, model: Model) -> Iterator[tuple[Sequence[Op], Kernel | Refused]]:
        """Every run of operations a step can plan on ``model``, seeded sampling aside (the target's pass, its head,
        and with drafting the verifying head and the drafter's passes), with its kernel; an operation that starts no
        run with a kernel, alone with its refusal."""
        at = Pass(programs=self.programs, blocks=self.blocks, configuration=self.configuration, layer=None, draft_pass=0, launch_tokens=1,
                  verifies=False, sampling="greedy")
        passes = [at.program("target")(model, at), at.program("head")(model, at)]
        if self.drafter is not None:
            passes += [at.program("head")(model, replace(at, verifies=True)), *self.drafter.passes(model, at)]
        for program in passes:
            i = 0
            while i < len(program):
                try:
                    kernel, n = self.match(program, i)
                except Refused as e:
                    yield program[i:i + 1], e
                    i += 1
                    continue
                yield program[i:i + n], kernel
                i += n

    @cached_property
    def regions(self) -> tuple[Mapping[str, Region], ...]:
        """Each rank's regions by parameter, an FP8 weight's scales in the layout the kernels at the innermost module
        holding its parameter read them in, the checkpoint's where they state none. Refused ``kernel-missing`` where two
        layouts differ."""
        return tuple(MappingProxyType({r.parameter: r for r in self._regions(model)}) for model in self.models)

    def _regions(self, model: Model) -> tuple[Region, ...]:
        held: dict[str, set[ScaleLayout]] = {}

        def layout(name: str) -> ScaleLayout:
            if not held:  # only a scale asks: a model without scales has regions where its programs plan in part
                for run, kernel in self.runs(model):
                    if not isinstance(kernel, Refused):
                        for op in run:
                            held.setdefault(op.module, set()).update(layouts(kernel))
            # Only dot-delimited ancestors can own this parameter. Search innermost first.
            module = name.rpartition(".")[0]
            while module and module not in held:
                module = module.rpartition(".")[0]
            found = held.get(module, set())
            if len(found) > 1:
                raise Refused("kernel-missing", f"{name}: the kernels at {module} read its scales in "
                                           f"{sorted(x.name for x in found)}")
            return next(iter(found), F32_BLOCKS)

        return regions(model, layout, {k: b.regions for k, b in self.blocks.items()})

    @property
    def registered(self) -> tuple[Region, ...]:
        """Every rank's regions, in rank order."""
        return tuple(r for rank in self.regions for r in rank.values())

    @property
    def pins(self) -> frozenset[Pin]:
        """Every pin a launch of this configuration's kernels can name, which serving must arm."""
        return frozenset().union(*(pins(k) for k in self.kernels.values() if not isinstance(k, NoKernel)))

    def kernel(self, *ops: OperationKey) -> Kernel:
        """The kernel of the run ``ops``. Refused ``kernel-missing`` where its row holds none, or there is no row."""
        found = self.kernels.get(ops)
        if found is not None and not isinstance(found, NoKernel):
            return found
        where = " + ".join(" ".join(k) for k in ops)
        where += f" on {self.configuration.card.arch} in mode {self.configuration.mode.value}"
        if found is None:
            raise Refused("kernel-missing", f"{where}: no choice")
        raise Refused("kernel-missing", f"{where}: {found.why}")

    def match(self, program: Sequence[Op], i: int) -> tuple[Kernel, int]:
        """The kernel of the longest run of ``program``'s operations from the ``i``th that a row names, and the run's
        length."""
        # A kernel cannot fuse more operations than its longest registered run.
        limit = max(map(len, self.kernels), default=1)
        keys = [(op.operation, op.format) for op in program[i:i + limit]]
        for n in range(len(keys), 1, -1):
            if tuple(keys[:n]) in self.kernels:
                return self.kernel(*keys[:n]), n
        return self.kernel(keys[0]), 1


# Planning a step: each rank runs the programs over the step's passes, asking each operation's kernel for its launches
# and wiring every input port of every call to where its value comes from.

LaunchRow = tuple[int, int] | None
"""A launch row: (request, position), or None for padding."""
PassValue = list[Source | None] | Output
"""A pass's value: one source a launch row (None where no call computed it), or one whole output. Within a
program a single call writing every row can stand for the list as one Output with a row slice."""


def _expand(value: Output, indices: Sequence[int] | None = None) -> list[Source | None]:
    """Expand one contiguous write, selecting only the rows needed for a scattered read."""
    assert value.rows is not None
    rows = range(value.rows.start, value.rows.stop)
    return [Output(call=value.call, port=value.port, rows=Slice(start=i, stop=i + 1), columns=value.columns)
            for i in (rows if indices is None else (rows[j] for j in indices))]


def plan_step(dispatch: Dispatch, requests: Mapping[int, Arrive], step: Step, replay_block: int,
              carry: Carry) -> tuple[StepPlan, Carry]:
    """The plan of ``step``, ``requests`` every request open in it: the target pass at the
    step's launch, its head, and with drafting the drafter's passes; and what it leaves the next step. Refused
    ``advice-malformed`` for a span of a request not open, a span past the launch, an input token never generated or
    a verifying span without its accepted count."""
    c = dispatch.configuration
    rows: list[LaunchRow] = []
    for s in step.spans:
        if s.request not in requests or s.length < 1:
            raise Refused("advice-malformed", f"step {step.step}: a span of request {s.request}, which is not open")
        rows += [(s.request, s.start + j) for j in range(s.length)]
    if len(rows) > step.launch_tokens:
        raise Refused("advice-malformed", f"step {step.step}: {len(rows)} tokens launched at {step.launch_tokens}")
    rows += [None] * (step.launch_tokens - len(rows))
    head, cont, verifies = _heads(c.drafting is not None, requests, step, carry.sampled_through)
    padded = [s for s in step.spans if step.padded_draft(s)]
    for s in padded:
        last = carry.sampled_through.get(s.request, requests[s.request].prompt_tokens - 1)
        if not c.drafting or s.length != c.drafting.tokens + 1 or last != s.start:
            raise Refused("advice-malformed", f"step {step.step}: invalid padded verification of request {s.request}")
    fmt = "greedy" if all(requests[s.request].sampling is Sampling.GREEDY for s in step.spans) else "seeded"
    tokens = {k: dict(v) for k, v in carry.tokens.items()}
    caches = {k: dict(v) for k, v in carry.caches.items()}
    planned: list[tuple[Planned, ...]] = []
    outputs: list[Mapping[int, tuple[Output, ...]]] = []
    at = Pass(programs=dispatch.programs, blocks=dispatch.blocks, configuration=c, layer=None, draft_pass=0, launch_tokens=len(rows),
              verifies=verifies, sampling=fmt)
    for rank, model in enumerate(dispatch.models):
        emits: dict[int, tuple[Output, ...]] = {}
        p = RankPlanner(dispatch, step.step, rank, caches)
        for span in padded:
            # V2 RequestState.add_request clears the draft buffer even on
            # resumption. Never bind the placeholders to preemption's drafts.
            history = tokens.setdefault((rank, span.request), {})
            for j in range(1, span.length):
                history[span.start + j] = Constant(words=(0,), bits=32)
        env = p.inputs(rows, requests, tokens)
        p.run(at.program("target")(model, at), env, rows, step.spans)
        h = p.select(env, head)
        p.run(at.program("head")(model, at), h, [rows[i] for i in head], spans(rows, head))
        sampled = h["tokens"]
        assert isinstance(sampled, list)
        for j, i in enumerate(head):
            row = rows[i]
            assert row is not None
            request, position = row
            if position <= cont[request][1] and position + 1 >= requests[request].prompt_tokens:
                tokens.setdefault((rank, request), {})[position + 1] = output(sampled[j])
            emits[request] = (*emits.get(request, ()), output(sampled[j]))
        outputs.append(MappingProxyType(emits))
        if dispatch.drafter is not None:
            dispatch.drafter.draft(p, at, rows, requests, env, cont, tokens)
        planned.append(tuple(p.planned))
    if len({len(x) for x in planned}) > 1:
        raise Refused("wiring-inexpressible", f"step {step.step}: the ranks' kernels predict different launch counts")
    plan = StepPlan(step=step.step, replay_block=replay_block, launches=tuple(planned),
                    emits=outputs[0], replicas=tuple(outputs[1:]))
    through = dict(carry.sampled_through)
    for request, (_, position) in cont.items():
        if position + 1 >= requests[request].prompt_tokens:
            through[request] = position + 1
    return plan, Carry(sampled_through=MappingProxyType(through),
                       tokens=MappingProxyType({k: MappingProxyType(v) for k, v in tokens.items()}),
                       caches=MappingProxyType({k: MappingProxyType(v) for k, v in caches.items()}))


def _heads(drafting: bool, requests: Mapping[int, Arrive], step: Step,
           sampled_through: Mapping[int, int]) -> tuple[list[int], dict[int, tuple[int, int]], bool]:
    """The launch rows the head computes logits at, and each request's continuing row and position: the row whose
    sampled token is the request's next input."""
    head: list[int] = []
    cont: dict[int, tuple[int, int]] = {}
    i = 0
    verifies = False
    for s in step.spans:
        # V2 clears drafts at preemption. A prefix hit can leave only previously
        # sampled output tokens to recompute. Its last row alone supplies logits.
        tail = (s.request not in step.accepted and step.cached.get(s.request) == s.start
                and sampled_through.get(s.request) == s.start + s.length - 1)
        if drafting and (s.start >= requests[s.request].prompt_tokens or step.padded_draft(s)) and not tail:
            verifies = True
            accepted = step.accepted.get(s.request)
            if accepted is None or not 0 <= accepted < s.length:
                raise Refused("advice-malformed", f"step {step.step}: request {s.request}'s accepted drafts")
            head += range(i, i + s.length)
            cont[s.request] = (i + accepted, s.start + accepted)
        else:
            head.append(i + s.length - 1)
            cont[s.request] = (i + s.length - 1, s.start + s.length - 1)
        i += s.length
    return head, cont, verifies


def spans(rows: Sequence[LaunchRow], indices: Sequence[int]) -> tuple[Span, ...]:
    """The spans of the launch rows ``indices``, padding left out."""
    out: list[Span] = []
    for i in indices:
        row = rows[i]
        if row is None:
            continue
        if out and out[-1].request == row[0] and out[-1].start + out[-1].length == row[1]:
            out[-1] = replace(out[-1], length=out[-1].length + 1)
        else:
            out.append(Span(request=row[0], start=row[1], length=1))
    return tuple(out)


def output(source: Source | None) -> Output:
    assert isinstance(source, Output)
    return source


@dataclass(frozen=True)
class _CachePrefix:
    """One cache's ordered writes and last merged read, valid until the next write."""

    positions: tuple[int, ...]
    end: int = 0
    sources: tuple[Source, ...] = ()


class RankPlanner:
    """One rank's planning of one step: its launches so far and the caches every rank's planning updates."""

    def __init__(self, dispatch: Dispatch, step: int, rank: int,
                 caches: dict[tuple[int, int | None, str, int], dict[int, Source]]) -> None:
        self.dispatch, self.model, self.step, self.rank, self.caches = dispatch, dispatch.models[rank], step, rank, caches
        self.planned: list[Planned] = []
        self._prefixes: dict[tuple[int, int | None, str, int], _CachePrefix] = {}
        self.regions = dispatch.regions[rank]
        self.rope = self.regions[parameter(self.model, "cos_sin", None)].name

    def inputs(self, rows: Sequence[LaunchRow], requests: Mapping[int, Arrive],
               tokens: Mapping[tuple[int, int], Mapping[int, Source]]) -> dict[str, PassValue]:
        """The target pass's tokens, positions and seeds, one a launch row."""
        def token(row: LaunchRow) -> Source:
            if row is None:
                return Advised(rows=1)
            request, position = row
            if position < requests[request].prompt_tokens:
                return Tokens(request=request, rows=Slice(start=position, stop=position + 1))
            got = tokens.get((self.rank, request), {}).get(position)
            if got is None:
                raise Refused("advice-malformed", f"step {self.step}: request {request}'s position {position} was "
                                                  "never generated")
            return got
        def seed(request: Arrive) -> int:
            if request.sampling is Sampling.GREEDY:
                return 0  # a greedy sampler reads no seed
            assert request.seed is not None  # Arrive refuses a sampling request without one
            return request.seed

        seeds: list[Source | None] = [Advised(rows=1) if r is None else
                                      Constant(words=(seed(requests[r[0]]),), bits=POSITION_BITS) for r in rows]
        return {"tokens": [token(r) for r in rows], "seeds": seeds, **self.positions(rows)}

    def positions(self, rows: Sequence[LaunchRow]) -> dict[str, PassValue]:
        """Each row's position, its request's keys through it, the rotary table's row at it, and the model's norm epsilon
        as f32, which every row reads, a padding row included."""
        return {"positions": [Advised(rows=1) if r is None else Constant(words=(r[1],), bits=POSITION_BITS)
                              for r in rows],
                "lengths": [Advised(rows=1) if r is None else Constant(words=(r[1] + 1,), bits=LENGTH_BITS) for r in rows],
                "rope": [Advised(rows=1) if r is None else
                         Weights(region=self.rope, rows=Slice(start=r[1], stop=r[1] + 1)) for r in rows],
                "eps": [Constant(words=(f32_bits(self.model.eps),), bits=32) for _ in rows]}

    def select(self, env: Mapping[str, PassValue], indices: Sequence[int]) -> dict[str, PassValue]:
        """``env``'s values at the launch rows ``indices``."""
        return {k: v if isinstance(v, Output) else pick(v, indices) for k, v in env.items()}

    def run(self, program: Sequence[Op], env: dict[str, PassValue], rows: Sequence[LaunchRow], spans: tuple[Span, ...],
            selected: tuple[int, ...] = ()) -> None:
        """Plan ``program`` over the launch ``rows``, each run of its operations by the kernel its dispatch row names,
        binding what each operation writes into ``env``; ``selected`` as `Invocation`'s."""
        i = 0
        while i < len(program):
            kernel, n = self.dispatch.match(program, i)
            run, i = program[i:i + n], i + n
            invocation = Invocation(layer=run[0].layer, spans=spans, launch_tokens=len(rows), module=run[0].module,
                          features=run[0].features, operands=frozenset(k for op in run for k in (*op.reads, *op.writes)),
                          selected=selected)
            carried = {(part, name) for part, op in enumerate(run) for name, read in op.reads.items()
                       if isinstance(read, Read) and read.carried}
            base, written = len(self.planned), dict[str, PassValue]()
            for li, launch in enumerate(kernel.launches(invocation, self.model, self.dispatch.configuration)):
                launch = shifted(launch, base, wired=False)
                if carried:
                    launch = replace(launch, calls=tuple(_carry_inputs(call, carried) for call in launch.calls))
                sources = []
                for ci, call in enumerate(launch.calls):
                    who = CallId(step=self.step, rank=self.rank, launch=base + li, call=ci)
                    sources.append(MappingProxyType({port: self.source(run, call, arg, env, rows, base, selected)
                                                     for port, arg in call.inputs.items()}))
                    for port, out in call.outputs.items():
                        op = _part(run, out)
                        if isinstance(out.holds, Operand) and out.holds.name in op.writes:
                            self.bind(op, op.writes[out.holds.name], who, port, call, out, rows, written)
                self.planned.append(Planned(launch=launch, operation="+".join(op.operation for op in run),
                                            layer=run[0].layer, sources=tuple(sources)))
            env.update(written)
        # Drafters and head selection see the same per-row values as a program with split writes.
        for key, value in env.items():
            if isinstance(value, Output) and value.rows is not None:
                env[key] = _expand(value)

    def source(self, run: Sequence[Op], call: Call, arg: Place, env: Mapping[str, PassValue], rows: Sequence[LaunchRow],
               base: int, selected: tuple[int, ...] = ()) -> tuple[Source, ...]:
        """Where ``arg`` of ``call`` comes from; a cache an operation reads by an earlier pass's selection, through each
        row's ``selected`` keys."""
        if isinstance(arg, Wired):
            cut = None if arg.rows is None else Slice(start=arg.rows.start, stop=arg.rows.stop)
            return (*(Output(call=CallId(step=self.step, rank=self.rank, launch=base + arg.launch, call=k), port=arg.port,
                             rows=cut, columns=arg.columns) for k in arg.calls),
                    *((Advised(rows=1, choice=arg.rest),) if arg.rest is not None else ()))
        span = call.rows if call.rows is not None else range(len(rows))
        if isinstance(arg, ZeroPad):
            return (arg,)
        if isinstance(arg, Advice):
            return (Advised(rows=len(span), choice=arg),)
        op = _part(run, arg)
        if isinstance(arg.holds, Parameter):
            name = f"{op.module}.{arg.holds.name}"
            if name not in self.regions:
                raise Refused("parameter-unmapped", name)
            return (Weights(region=self.regions[name].name, rows=None),)
        read = op.reads.get(arg.holds.name)
        if read is None:
            raise Refused("kernel-missing", f"{op.module}: the kernel reads {arg.holds.name!r}, which "
                                       f"{op.operation} does not have")
        if not isinstance(read, Cache) and any(read.key in o.writes.values() for o in run[:arg.part]):
            raise Refused("kernel-missing", f"{op.module}: the kernel reads {read.key!r} as an operand of {op.operation}, "
                                       "which an earlier operation of its run writes: it wires it")
        if isinstance(read, Cache):
            ends: dict[int, int] = {}
            reused = bool(selected) and "selection" in op.reads
            for i in span:
                row = rows[i]
                if row is not None:
                    request, position = row
                    ends[request] = max(ends.get(request, 0), selected[i] if reused else position + 1)
            return tuple(x for request, end in ends.items() for x in self.cache(op, read.name, request, end))
        if isinstance(read, Read) and read.prefix:
            return self.value(op, read.key, _within(read.columns, arg.holds.columns, op), env, rows, _prefix(rows, span))
        own = self.value(op, read.key, _within(None if isinstance(read, Gathered) else read.columns, arg.holds.columns,
                                               op), env, rows, span)
        if isinstance(read, Read):
            return own
        return tuple(replace(x, call=replace(x.call, rank=r)) if isinstance(x, Output) else x
                     for r in range(self.model.world) for x in own)

    def value(self, op: Op, key: str, columns: Columns | None, env: Mapping[str, PassValue], rows: Sequence[LaunchRow],
              span: Sequence[int]) -> tuple[Source, ...]:
        """``key`` at the rows ``span``; a padding row no call computed holds what the engine left there."""
        v = env.get(key)
        if v is None:
            raise Refused("wiring-inexpressible", f"step {self.step}: {op.module} reads {key!r}, which no operation of "
                                               "the pass computed")
        if isinstance(v, Output):
            if v.rows is None:
                return (v if v.columns == columns else replace(v, columns=columns),)
            if isinstance(span, range) and span.step == 1 and 0 <= span.start < span.stop <= v.rows.stop - v.rows.start:
                cut = Slice(start=v.rows.start + span.start, stop=v.rows.start + span.stop)
                return (Output(call=v.call, port=v.port, rows=cut, columns=columns),)
            pieces = _expand(v, span)
        else:
            pieces = [Advised(rows=1) if v[i] is None and rows[i] is None else v[i] for i in span]
        if any(x is None for x in pieces):
            raise Refused("wiring-inexpressible", f"step {self.step}: {op.module} reads rows of {key!r} no call computed")
        return tuple(replace(x, columns=columns) if isinstance(x, Output) and x.columns != columns else x
                     for x in _merge([x for x in pieces if x is not None], cut=True))

    def cache(self, op: Op, name: str, request: int, end: int) -> tuple[Source, ...]:
        # Causal attention reads growing prefixes. Merge only the new positions
        # with the previous runs. A shorter read starts over at position zero.
        key = self.rank, op.layer, name, request
        held = self.caches.get(key, {})
        prefix = self._prefixes.get(key)
        if prefix is None:
            prefix = _CachePrefix(tuple(sorted(held)))
        if end == prefix.end:
            return prefix.sources
        start = prefix.end if end > prefix.end else 0
        out = list(prefix.sources) if start else []
        positions = prefix.positions
        for position in positions[bisect_left(positions, start):bisect_left(positions, end)]:
            if position > start:
                out.append(Carried(cache=name, rank=self.rank, layer=op.layer, request=request,
                                   rows=Slice(start=start, stop=position)))
            out.append(held[position])
            start = position + 1
        if start < end:
            out.append(Carried(cache=name, rank=self.rank, layer=op.layer, request=request,
                               rows=Slice(start=start, stop=end)))
        sources = tuple(_merge(out))
        self._prefixes[key] = _CachePrefix(positions, end, sources)
        return sources

    def bind(self, op: Op, target: str | Cache, who: CallId, port: str, call: Call, out: Argument, rows: Sequence[LaunchRow],
             written: dict[str, PassValue]) -> None:
        """Bind output ``port`` of call ``who``: into a cache at once, since a later call of the same operation may
        read it; into the pass's values once the operation is planned."""
        first = call.rows.start if call.rows is not None else 0
        span = call.rows if call.rows is not None else range(len(rows))
        if isinstance(target, Cache):
            for i in span:
                row = rows[i]
                if row is not None:
                    request, position = row
                    key = self.rank, op.layer, target.name, request
                    self._prefixes.pop(key, None)
                    self.caches.setdefault(key, {})[position] = Output(
                        call=who, port=port, rows=Slice(start=i - first, stop=i - first + 1), columns=None)
            return
        if out.rows is not Rows.PER_TOKEN and not isinstance(out.rows, tuple):
            written[target] = Output(call=who, port=port, rows=None, columns=None)
            return
        if span == range(len(rows)):
            written[target] = Output(call=who, port=port, rows=Slice(start=0, stop=len(rows)), columns=None)
            return
        per = written.get(target)
        if not isinstance(per, list):
            per = written[target] = _expand(per) if per is not None and per.rows is not None else [None] * len(rows)
        for i in span:
            per[i] = Output(call=who, port=port, rows=Slice(start=i - first, stop=i - first + 1), columns=None)


def _within(outer: Columns | None, inner: Columns | None, op: Op) -> Columns | None:
    """The columns ``inner`` of a value already cut to ``outer``, as columns of the whole value."""
    if outer is None or inner is None:
        return inner or outer
    if outer.count != 1:
        raise Refused("wiring-inexpressible", f"{op.module}: a column cut of a strided cut of a value")
    return Columns(offset=outer.offset + inner.offset, width=inner.width, stride=inner.stride, count=inner.count)


def _prefix(rows: Sequence[LaunchRow], span: range) -> list[int]:
    """The launch rows of each request of ``span``'s rows at its positions up to the row's, in launch order."""
    ends: dict[int, int] = {}
    for row in (rows[i] for i in span):
        if row is not None:
            ends[row[0]] = max(ends.get(row[0], -1), row[1])
    return [i for i, row in enumerate(rows) if row is not None and row[1] <= ends.get(row[0], -1)]


def _carry_inputs(call: Call, carried: set[tuple[int, str]]) -> Call:
    """Propagate the pass's copy boundary to the physical arguments, including those of fused calls."""
    inputs = dict(call.inputs)
    for port, arg in inputs.items():
        if isinstance(arg, Argument) and isinstance(arg.holds, Operand) and (arg.part, arg.holds.name) in carried:
            inputs[port] = replace(arg, carried=True)
    return replace(call, inputs=inputs)


def _part(run: Sequence[Op], arg: Argument) -> Op:
    if not 0 <= arg.part < len(run):
        raise Refused("kernel-missing", f"{run[0].module}: a port of part {arg.part} of a run of {len(run)} operations")
    return run[arg.part]


def pick(v: PassValue, indices: Sequence[int]) -> PassValue:
    """``v`` at the launch rows ``indices``."""
    return v if isinstance(v, Output) else [v[i] for i in indices]


def _continues(head: Source, x: Source, cut: bool) -> bool:
    """Whether ``x`` is of the value ``head`` begins a run of, their rows aside."""
    if type(x) is not type(head):
        return False
    if isinstance(x, Output) and isinstance(head, Output):
        return x.call == head.call and x.port == head.port and (cut or x.columns == head.columns)
    if isinstance(x, Weights) and isinstance(head, Weights):
        return x.region == head.region
    if isinstance(x, Tokens) and isinstance(head, Tokens):
        return x.request == head.request
    if isinstance(x, Carried) and isinstance(head, Carried):
        return (x.cache, x.rank, x.layer, x.request) == (head.cache, head.rank, head.layer, head.request)
    if isinstance(x, Constant) and isinstance(head, Constant):
        return x.bits == head.bits
    return isinstance(x, Advised) and isinstance(head, Advised) and x.choice == head.choice


def _merge(pieces: Sequence[Source], cut: bool = False) -> list[Source]:
    """Adjacent pieces of one value joined: consecutive rows of one output, one request's prompt or cache, constants
    of one width, padding. With ``cut`` an output's pieces join whatever their columns, which the caller then sets.
    A run is built once, at its end, so joining a value's pieces is linear in them."""
    if len(pieces) <= 1:
        return list(pieces)
    out: list[Source] = []
    head: Source | None = None
    n = stop = count = 0
    words: list[int] = []

    def end() -> None:
        if head is None:
            return
        if n == 1:
            out.append(head)
        elif isinstance(head, Constant):
            out.append(Constant(words=tuple(words), bits=head.bits))
        elif isinstance(head, Advised):
            out.append(replace(head, rows=count))
        else:
            assert not isinstance(head, ZeroPad) and head.rows is not None
            out.append(replace(head, rows=Slice(start=head.rows.start, stop=stop)))

    for x in pieces:
        if isinstance(x, ZeroPad):
            raise Refused("wiring-inexpressible", "zero padding must occupy a whole port")
        joins = head is not None and _continues(head, x, cut)
        if joins and not isinstance(x, (Constant, Advised)):
            assert head is not None and not isinstance(head, (Constant, Advised, ZeroPad))
            joins = x.rows is not None and head.rows is not None and x.rows.start == stop
        if not joins:
            end()
            head, n = x, 0
            words = []
            count = 0
        n += 1
        if isinstance(x, Constant):
            words.extend(x.words)
        elif isinstance(x, Advised):
            count += x.rows
        elif x.rows is not None:
            stop = x.rows.stop
    end()
    return out
