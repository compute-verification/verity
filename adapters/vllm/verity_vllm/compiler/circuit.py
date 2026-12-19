"""The plans of an epoch to the circuit description: a template per bound Definition, an instance per application,
each input port the slices its plan's sources name; and each template's proof-block precheck, beside it."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from verity.circuits.codec import descriptor_id
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.types import Array, RecordType, Tuple, Type, Value
from verity.commitments.periods import interface as I

from ..advice import Boundary
from ..errors import Refused
from ..kernels.kernel import Argument, Call, Rows, Wired
from ..model.weights import Region
from . import description as D
from .plan import Advised, CallId, Carried, Constant, Output, Source, StepPlan, Tokens, Weights


@dataclass(frozen=True, kw_only=True)
class ReplayBlock:
    """The first level: the steps ``steps`` the second engine replays from the KV state copied out at boundary
    ``boundary``."""

    boundary: int
    steps: range


Written = Mapping[tuple[int, int | None, str, int], Mapping[int, tuple[tuple[int, Source], ...]]]
"""Each cache row the epoch's plans wrote, by (rank, layer, cache, request) and position: each write's replay block and
writer, in the order written."""


@dataclass(frozen=True, kw_only=True)
class Held:
    """What the plans alone do not say: each request's prompt length, the requests open before the epoch, and every
    cache row written."""

    prompts: Mapping[int, int]
    before: frozenset[int]
    written: Written


@dataclass(frozen=True, kw_only=True)
class Emitted:
    """The description, its templates by id, and the replay blocks."""

    description: D.CircuitDescription
    catalog: Mapping[str, D.CircuitTemplate]
    replay_blocks: tuple[ReplayBlock, ...]


@dataclass(frozen=True, kw_only=True)
class Prechecked:
    """The plans' ``calls``, those whose template the current proof backend's precheck accepts, the calls refused by
    which of its conditions (`REFUSED`), and each refused template's message."""

    calls: int
    accepted: int
    refused: Mapping[str, int]
    messages: Mapping[str, str]


#: the precheck's conditions (`interface.check_proof_block`), each a template refused on it
REFUSED: Mapping[str, str] = {
    "layout": "a port that is not whole 16-bit words of one leaf width",
    "rows": "more rows than a proof block holds",
    "small": "no row long enough to hold the sha512x3 range",
    "size": "rows alone past a Flock block's size",
}


def circuit(plans: Sequence[StepPlan], boundaries: Sequence[Boundary], regions: Sequence[Region], held: Held) -> Emitted:
    """The description of ``plans``, its registered slots ``regions`` and its replay blocks cut at ``boundaries``,
    checked (`description.check`) before any coin."""
    plans = sorted(plans, key=lambda p: p.step)
    blocks = replay_blocks(plans, boundaries)
    e = _Emitter(plans, {r.name: r for r in regions}, held)
    for p in plans:
        for launch in range(max(map(len, p.launches), default=0)):
            for rank, launches in enumerate(p.launches):
                for call in range(len(launches[launch].launch.calls) if launch < len(launches) else 0):
                    e.call(CallId(step=p.step, rank=rank, launch=launch, call=call))
    outputs = tuple(e.port([u for o in emits for u in e.produced(o)], None, f"step {p.step} request {request}'s tokens")
                    for p in plans for request, emits in p.emits.items())
    d = D.CircuitDescription(inputs=e.slots(), origins=e.origins, instances=tuple(e.instances), outputs=outputs)
    catalog = {t.tid: t.template for t in e.templates.values()}
    D.check(d, catalog)
    return Emitted(description=d, catalog=catalog, replay_blocks=blocks)


def prechecked(plans: Sequence[StepPlan]) -> Prechecked:
    """Each call's template held to the proof backend's precheck, which neither refuses nor changes the circuit."""
    seen: dict[int, _Template] = {}
    calls = Counter(_template(c, seen).tid for p in plans for launches in p.launches for x in launches for c in x.launch.calls)
    templates = {t.tid: t for t in seen.values()}
    refused: Counter[str] = Counter()
    messages = {}
    for tid, n in calls.items():
        if (why := _precheck(templates[tid])) is not None:
            refused[why[0]] += n
            messages[tid] = why[1]
    return Prechecked(calls=sum(calls.values()), accepted=sum(calls.values()) - sum(refused.values()),
                      refused=dict(sorted(refused.items())), messages=messages)


def _precheck(t: _Template) -> tuple[str, str] | None:
    """The condition the precheck refuses ``t`` on and its message. A template of more than 2^K_MAX bits in or out is
    refused on ``size`` by `proof_block_k_log` alone: the precheck counts a port's leaves one by one."""
    if max(sum(t.template.inputs), sum(t.template.outputs)) > 1 << I.K_MAX:
        k = I.proof_block_k_log([b // 8 for b in t.template.inputs], [-(-b // 16) * 2 for b in t.template.outputs])
        return "size", f"{t.tid}: its rows alone need a Flock block of 2^{k} bits, past 2^{I.K_MAX}"
    try:
        lay = I.layout(t.fn)
    except ValueError as e:
        return "layout", str(e)
    try:
        I.check_proof_block(t.fn)
    except ValueError as e:
        rows = [2 * w for _, w in lay.rows] + [2 * w for _, w in lay.outs]
        return ("rows" if len(rows) > I.MAX_ROWS else "small" if max(rows) <= I.LAST_BLOCK_BYTES else "size"), str(e)
    return None


def replay_blocks(plans: Sequence[StepPlan], boundaries: Sequence[Boundary]) -> tuple[ReplayBlock, ...]:
    """Replay block ``k`` runs from boundary ``k``'s step to the next boundary's, the last to the last step planned.
    Refused ``advice-malformed`` unless the boundaries are numbered in order, every plan is in its block and no step
    is planned twice."""
    bs = sorted(boundaries, key=lambda b: b.boundary)
    starts = [b.before_step for b in bs]
    if [b.boundary for b in bs] != list(range(len(bs))) or starts != sorted(starts):
        raise Refused("advice-malformed", f"boundaries {[(b.boundary, b.before_step) for b in bs]} are not numbered "
                                          "from 0 in the order of their steps")
    last = max([p.step + 1 for p in plans] + starts[-1:])
    blocks = tuple(ReplayBlock(boundary=b.boundary, steps=range(s, e)) for b, s, e in zip(bs, starts, [*starts[1:], last]))
    steps = [p.step for p in plans]
    for p in plans:
        if not 0 <= p.replay_block < len(blocks) or p.step not in blocks[p.replay_block].steps:
            raise Refused("advice-malformed", f"step {p.step} is planned in replay block {p.replay_block}, which does "
                                              "not hold it")
    if len(set(steps)) != len(steps):
        raise Refused("advice-malformed", f"a step is planned twice among {steps}")
    return blocks


def bits(ty: Type) -> int:
    """``ty``'s bits, counted structurally."""
    if isinstance(ty, Value):
        return ty.w
    if isinstance(ty, Array):
        return ty.n * bits(ty.elem)
    if isinstance(ty, Tuple):
        return sum(map(bits, ty.fields))
    if isinstance(ty, RecordType):
        return sum(bits(t) for _, t in ty.fields)
    raise TypeError(f"{ty!r} is no type of the circuit language")


def applications(call: Call) -> int:
    """How many times ``call`` applies its Definition: once a row of a per-row call, else once."""
    return len(call.rows) if call.per_row and call.rows is not None and len(call.rows) > 1 else 1


@dataclass(frozen=True)
class _Template:
    """``params`` the input ports in signature order, ``outs`` each output's index by a record's field names and
    ``o<j>``, ``leaves`` each input's and ``elements`` each output's leaf width (None where its leaves have several),
    and ``fields`` each output's fields as (first bit, bits, leaf width): a tuple's, else the output whole."""

    fn: Any
    tid: str
    template: D.CircuitTemplate
    params: tuple[str, ...]
    outs: Mapping[str, int]
    leaves: tuple[int | None, ...]
    elements: tuple[int | None, ...]
    fields: tuple[tuple[tuple[int, int, int | None], ...], ...]

    def out(self, call: Call, port: str) -> tuple[int, int, int, int | None] | None:
        """Call port ``port``'s output index, first bit, bits and leaf width: the output of its name, else of its place
        among the call's outputs, else that field of a single tuple output with as many fields as the call has
        outputs."""
        names = list(call.outputs)
        if port in self.outs and len(names) == len(self.fields):
            j = self.outs[port]
        elif port in names and len(names) == len(self.fields):
            j = names.index(port)
        elif port in names and len(self.fields) == 1 and len(self.fields[0]) == len(names):
            return 0, *self.fields[0][names.index(port)]
        else:
            return None
        return j, 0, self.template.outputs[j], self.elements[j]


def _template(call: Call, seen: dict[int, _Template]) -> _Template:
    """The template of ``call``'s bound Definition; `bind` returns one object a binding, which ``seen`` keeps alive."""
    fn = bind(cast(CompositeDefinition, call.definition), **call.statics)
    if (t := seen.get(id(fn))) is None:
        params, ret = fn.signature()
        fields = list(ret.fields) if isinstance(ret, RecordType) else [ret]
        out = [f[1] if isinstance(f, tuple) else f for f in fields]
        names = {f"o{j}": j for j in range(len(out))} | {f[0]: j for j, f in enumerate(fields) if isinstance(f, tuple)}
        t = seen[id(fn)] = _Template(fn, descriptor_id(fn), D.CircuitTemplate(
            inputs=tuple(bits(ty) for _, ty in params), outputs=tuple(map(bits, out))), tuple(p for p, _ in params),
            names, tuple(ty.homogeneous_width() for _, ty in params), tuple(ty.homogeneous_width() for ty in out),
            tuple(map(_fields, out)))
    return t


def _fields(ty: Type) -> tuple[tuple[int, int, int | None], ...]:
    parts = list(ty.fields) if isinstance(ty, Tuple) else [ty]
    starts = [0]
    for f in parts:
        starts.append(starts[-1] + bits(f))
    return tuple((at, bits(f), f.homogeneous_width()) for at, f in zip(starts, parts))


@dataclass(frozen=True)
class _Known:
    """One row of a port's value, of known bits."""

    bits: int
    slices: tuple[D.Slice, ...]


@dataclass(frozen=True)
class _Rows:
    """``rows`` rows from row ``first`` of the input slot ``slot`` (of advice where None, a slot of its own for each
    instance and piece ``piece``), each as wide as the reading port leaves."""

    slot: str | None
    origin: D.Origin
    first: int
    rows: int
    piece: int


_Unit = _Known | _Rows


class _Emitter:
    def __init__(self, plans: Sequence[StepPlan], regions: Mapping[str, Region], held: Held) -> None:
        self.plans, self.regions, self.held = {p.step: p for p in plans}, regions, held
        self.templates: dict[int, _Template] = {}
        self.instances: list[D.Instance] = []
        self.origins: dict[str, D.Origin] = {}
        self.sizes: dict[str, int] = {}
        self.widths: dict[str, int] = {}
        self.rows: dict[str, int] = {}
        self.positions: dict[tuple[int, int | None, str, int], list[int]] = {}

    def slots(self) -> tuple[tuple[str, int], ...]:
        return tuple((name, self.sizes[name] if name in self.sizes else self.rows[name] * self.widths[name])
                     for name in self.origins)

    def call(self, at: CallId) -> None:
        planned = self.plans[at.step].launches[at.rank][at.launch]
        call, sources = planned.launch.calls[at.call], planned.sources[at.call]
        t = _template(call, self.templates)
        where = f"step {at.step} rank {at.rank} launch {at.launch} call {at.call} {t.tid}"
        if set(sources) != set(t.params):
            raise Refused("circuit-malformed", f"{where}: sources for {sorted(sources)}, ports {sorted(t.params)}")
        n = applications(call)
        block = self.plans[at.step].replay_block
        ports: list[list[list[_Unit]]] = []
        for name, size, leaf in zip(t.params, t.template.inputs, t.leaves):
            pieces = [self.units(piece, k, block, f"{where} {name}", (size, leaf)) for k, piece in enumerate(sources[name])]
            place = call.inputs[name]
            if n > 1 and (isinstance(place, Wired) or (isinstance(place, Argument) and place.rows is Rows.PER_TOKEN)):
                rows = [[r for u in units for r in _each_row(u)] for units in pieces]
                if sum(map(len, rows)) == n:
                    ports.append([[u] for units in rows for u in units])
                elif all(len(units) == n for units in rows):
                    ports.append([[units[r] for units in rows] for r in range(n)])
                else:
                    raise Refused("circuit-malformed", f"{where} {name}: pieces of {[len(u) for u in rows]} rows for "
                                                       f"{n} applications")
            else:
                ports.append([[u for units in pieces for u in units]] * n)
        for row in range(n):
            path = (at.step, at.rank, at.launch, at.call, row)
            inputs = tuple(self.port(ports[i][row], bits, f"{where} {name}", f"advice/{'.'.join(map(str, path))}/{name}")
                           for i, (name, bits) in enumerate(zip(t.params, t.template.inputs)))
            self.instances.append(D.Instance(template=t.tid, replay_block=block, step=at.step, rank=at.rank,
                                             launch=at.launch, call=at.call, row=row, inputs=inputs))

    def port(self, units: Sequence[_Unit], size: int | None, where: str, advice: str = "") -> D.Port:
        """The slices of ``units`` as a port of ``size`` bits (None: of the bits they make), each row of a slot as wide
        as the bits the known rows leave; piece ``k``'s advice is the slot ``advice/k``."""
        known = sum(u.bits for u in units if isinstance(u, _Known))
        unknown = sum(u.rows for u in units if isinstance(u, _Rows))
        width = 0
        if unknown:
            if size is None or (size - known) % unknown or size <= known:
                raise Refused("circuit-malformed", f"{where}: {unknown} rows of no stated width beside {known} bits do "
                                                   f"not make its {size}")
            width = (size - known) // unknown
        out: list[D.Slice] = []
        advised: dict[int, int] = {}
        for u in units:
            if isinstance(u, _Known):
                out += u.slices
                continue
            slot, first = u.slot, u.first
            if slot is None:
                slot, first = f"{advice}/{u.piece}", advised.get(u.piece, 0)
                advised[u.piece] = first + u.rows
            self.slot(slot, u.origin, width, first + u.rows, where)
            out.append(D.Slice(source=slot, start=first * width, bits=u.rows * width))
        return _joined(out)

    def slot(self, name: str, origin: D.Origin, width: int, rows: int, where: str) -> None:
        """Input slot ``name`` read in rows of ``width`` bits, to row ``rows``."""
        self.origins[name] = origin
        if origin is D.Origin.REGISTERED:
            return
        if self.widths.setdefault(name, width) != width:
            raise Refused("circuit-malformed", f"{where}: {name} read in rows of {width} bits and of {self.widths[name]}")
        if origin is D.Origin.INGRESS:
            self.sizes[name] = self.held.prompts[int(name.split("/")[1])] * width
        self.rows[name] = max(self.rows.get(name, 0), rows)

    def units(self, piece: Source, k: int, block: int, where: str, port: tuple[int, int | None]) -> list[_Unit]:
        """The rows of ``piece``, the ``k``th of a port of ``port`` bits and leaf width read in replay block ``block``."""
        if isinstance(piece, Output):
            return self.produced(piece)
        if isinstance(piece, Constant):
            return [_Known(piece.bits, (D.Slice(source=D.Literal(bits=piece.bits, value=w), start=0, bits=piece.bits),))
                    for w in piece.words]
        if isinstance(piece, Advised):
            return [_Rows(None, D.Origin.ADVICE, 0, piece.rows, k)]
        if isinstance(piece, Tokens):
            if piece.request not in self.held.prompts:
                raise Refused("circuit-malformed", f"{where}: the prompt of request {piece.request}, which never arrived")
            return [_Rows(f"prompt/{piece.request}", D.Origin.INGRESS, piece.rows.start,
                          piece.rows.stop - piece.rows.start, k)]
        if isinstance(piece, Weights):
            return self.registered(piece, k, where, port)
        return self.carried(piece, k, block, where)

    def registered(self, piece: Weights, k: int, where: str, port: tuple[int, int | None]) -> list[_Unit]:
        """Refused ``wiring-inexpressible`` for a region read whole at another leaf width and bit length: its values
        converted, which no slice states."""
        region = self.regions.get(piece.region)
        if region is None:
            raise Refused("parameter-unmapped", f"{piece.region} is no region of the registered weights")
        size, leaf = port
        if piece.rows is None and leaf not in (None, region.leaf_bits) and size != region.leaves * region.leaf_bits:
            raise Refused("wiring-inexpressible", f"{where}: {region.name}'s {region.leaf_bits}-bit leaves read as "
                                                  f"{leaf}-bit ones, a conversion")
        self.origins[region.name] = D.Origin.REGISTERED
        self.sizes[region.name] = region.leaves * region.leaf_bits
        if piece.rows is None:
            return [_Known(self.sizes[region.name], (D.Slice(source=region.name, start=0, bits=self.sizes[region.name]),))]
        return [_Rows(region.name, D.Origin.REGISTERED, piece.rows.start, piece.rows.stop - piece.rows.start, k)]

    def carried(self, piece: Carried, k: int, block: int, where: str) -> list[_Unit]:
        """Each row's last writer in an earlier replay block of the epoch, else the state before it; a row of a request
        that arrived in the epoch has a writer, or another request computed it."""
        key = (piece.rank, piece.layer, piece.cache, piece.request)
        written = self.held.written.get(key, {})
        if key not in self.positions:
            self.positions[key] = sorted(written)
        out: list[_Unit] = []
        at = piece.rows.start
        positions = self.positions[key]
        for p in positions[bisect_left(positions, piece.rows.start):bisect_left(positions, piece.rows.stop)]:
            writer = next((w for b, w in reversed(written[p]) if b < block), None)
            if writer is None:
                continue
            out += self.prior(piece, at, p, k, where)
            assert isinstance(writer, Output)
            out += self.produced(writer)
            at = p + 1
        return out + self.prior(piece, at, piece.rows.stop, k, where)

    def prior(self, piece: Carried, start: int, stop: int, k: int, where: str) -> list[_Unit]:
        if start >= stop:
            return []
        if piece.request not in self.held.before:
            raise Refused("prefix-unattributed", f"{where}: request {piece.request}'s {piece.cache} rows {start} to "
                                                 f"{stop} at layer {piece.layer}, which no call of it wrote")
        slot = f"prior/r{piece.rank}/{piece.cache}/{'-' if piece.layer is None else piece.layer}/{piece.request}"
        return [_Rows(slot, D.Origin.PRIOR, start, stop - start, k)]

    def produced(self, piece: Output) -> list[_Unit]:
        """``piece``'s rows: an instance's output each, a per-row call's; a row of the one, a call's over rows."""
        c = piece.call
        plan = self.plans.get(c.step)
        launches = plan.launches[c.rank] if plan is not None and 0 <= c.rank < len(plan.launches) else ()
        calls = launches[c.launch].launch.calls if 0 <= c.launch < len(launches) else ()
        if not 0 <= c.call < len(calls):
            raise Refused("circuit-malformed", f"{c} {piece.port}: no planned call")
        call = calls[c.call]
        t = _template(call, self.templates)
        out = t.out(call, piece.port)
        if out is None:
            raise Refused("circuit-malformed", f"{c} {piece.port}: no output of {t.tid}")
        j, first, size, e = out
        place = call.outputs[piece.port]
        n, apps = (len(call.rows) if call.rows is not None and place.rows is Rows.PER_TOKEN else 1), applications(call)
        if apps == 1 and size % n:
            raise Refused("circuit-malformed", f"{c} {piece.port}: {size} bits in {n} rows")
        row = size if apps > 1 else size // n
        rows = range(n if apps == 1 else apps)
        if piece.rows is not None:
            if not 0 <= piece.rows.start < piece.rows.stop <= len(rows):
                raise Refused("circuit-malformed", f"{c} {piece.port}: rows {piece.rows.start} to {piece.rows.stop} of "
                                                   f"{len(rows)}")
            rows = rows[piece.rows.start:piece.rows.stop]
        units: list[_Unit] = []
        for r in rows:
            source = D.Output(instance=(c.step, c.rank, c.launch, c.call, r if apps > 1 else 0), port=j)
            start = first + (0 if apps > 1 else r * row)
            if piece.columns is None:
                units.append(_Known(row, (D.Slice(source=source, start=start, bits=row),)))
                continue
            cut = piece.columns
            if e is None:
                raise Refused("circuit-malformed", f"{c} {piece.port}: a column cut of leaves of several widths")
            axes = ((cut.count, cut.stride * e),) if cut.count > 1 else ()
            units.append(_Known(cut.width * cut.count * e, (D.Slice(source=source, start=start + cut.offset * e,
                                                                    bits=cut.width * e, axes=axes),)))
        return units


def _each_row(u: _Unit) -> list[_Unit]:
    return [u] if isinstance(u, _Known) else [_Rows(u.slot, u.origin, u.first + i, 1, u.piece) for i in range(u.rows)]


def _joined(slices: Sequence[D.Slice]) -> D.Port:
    """Slices of one source joined: contiguous bits into one, equal reads at equal steps into an axis, literals into one."""
    out: list[D.Slice] = []
    for s in slices:
        last = out[-1] if out else None
        if last is None:
            out.append(s)
            continue
        a, b = last.source, s.source
        if isinstance(a, D.Literal) and isinstance(b, D.Literal) and (last.start, last.bits, last.axes, s.start, s.bits,
                                                                      s.axes) == (0, a.bits, (), 0, b.bits, ()):
            joined = D.Literal(bits=a.bits + b.bits, value=a.value | b.value << a.bits)
            out[-1] = D.Slice(source=joined, start=0, bits=joined.bits)
        elif a != b or isinstance(a, D.Literal):
            out.append(s)
        elif not last.axes and not s.axes and last.start + last.bits == s.start:
            out[-1] = D.Slice(source=a, start=last.start, bits=last.bits + s.bits)
        elif last.axes and last.axes[1:] == s.axes and s.bits == last.bits and \
                s.start == last.start + last.axes[0][0] * last.axes[0][1]:
            (n, step), *rest = last.axes
            out[-1] = D.Slice(source=a, start=last.start, bits=last.bits, axes=((n + 1, step), *rest))
        elif last.axes == s.axes and s.bits == last.bits and s.start > last.start:
            out[-1] = D.Slice(source=a, start=last.start, bits=last.bits, axes=((2, s.start - last.start), *s.axes))
        else:
            out.append(s)
    return tuple(out)
