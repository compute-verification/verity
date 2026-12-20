"""The plans of an epoch to a Program in Verity's circuit language: a call or batch node per planned call, a scan over
each run of equal layer segments, the inputs as registered and run parameters; and each Definition's proof-block
precheck, beside it."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, cached_property
from math import prod
from typing import Any, Literal, cast

from verity.circuits import codec
from verity.circuits.codec import descriptor_id
from verity.circuits.defs import Builder, CompositeDefinition, PrimitiveDefinition, SpecializedDefinition, bind
from verity.circuits.ops.prims import const
from verity.circuits.program import Program
from verity.circuits.refs import Affine, Coll, Refs, as_grid, concat, spell
from verity.circuits.types import Array, RecordType, Tuple, Type, Value, field_starts, field_types, range_widths
from verity.commitments.periods import interface as I

from ..advice import Boundary
from ..errors import Refused
from ..kernels.kernel import Advice, Argument, Call, Rows, Wired, ZeroPad
from ..model.weights import Region
from .plan import Advised, CallId, Carried, Constant, Output, Source, StepPlan, Tokens, Weights


@dataclass(frozen=True, kw_only=True)
class ReplayBlock:
    """The first level: the steps ``steps`` the second engine replays from the KV state copied out at boundary
    ``boundary``."""

    boundary: int
    steps: range


@dataclass(frozen=True)
class Application:
    """One application of a kernel's Definition, named by its place in the Program's root: each (node, member) step
    from the root, a scan's member its iteration, the last a call's or a batch's; it applies row ``row`` of the plan's
    call ``call``, in replay block ``replay_block``."""

    path: tuple[tuple[int, int], ...]
    call: CallId = field(compare=False)
    row: int = field(compare=False)
    replay_block: int = field(compare=False)
    definition: str = field(compare=False)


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
class Chosen:
    """``count`` leaves of ``width`` bits, each ``leaf``: a run of an advised piece's canonical choice."""

    leaf: int
    width: int
    count: int


Canonical = Mapping[tuple[CallId, str, int], tuple[Chosen, ...]]
"""The canonical advice of an epoch's plans: by call, input port and piece (its index among the port's sources), each
advised piece's leaves that hold a `kernel.Advice`'s choice."""

Role = Literal["registration", "prompt", "prior", "advice"]


@dataclass(frozen=True, kw_only=True)
class Part:
    """Leaves ``first`` to ``first + leaves`` of an input: its group ``group`` (a layer, a (step, layer) or None), for a
    registered input its region ``region`` (`model.weights.Region.name`)."""

    group: Any
    first: int
    leaves: int
    region: str | None = None


@dataclass(frozen=True, kw_only=True)
class Input:
    """The program function's parameter ``index``, ``name``: its role, its leaves of ``width`` bits, ``bits`` in all,
    and its groups in order."""

    index: int
    name: str
    role: Role
    width: int
    bits: int
    parts: tuple[Part, ...]


def _advice_bits(inputs: Sequence[Input]) -> int:
    return sum(i.bits for i in inputs if i.role == "advice")


@dataclass(frozen=True, kw_only=True)
class Emitted:
    """The program function ``fn``, its parameters bound at registration ``registered``, the replay blocks, the
    applications in the root's order, the canonical ``advice`` its advice inputs hold, and each parameter's role
    ``inputs``, in parameter order."""

    fn: SpecializedDefinition
    registered: tuple[str, ...]
    replay_blocks: tuple[ReplayBlock, ...]
    applications: tuple[Application, ...]
    advice: Canonical = field(hash=False)
    inputs: tuple[Input, ...] = field(compare=False)

    @property
    def advice_bits(self) -> int:
        """The bits of its advice inputs, each charged at its width: canonical choices and the rows the engine left (a
        launch's padding) alike."""
        return _advice_bits(self.inputs)

    @cached_property
    def program(self) -> Program:
        """The Program: its Boolean map and port check build every Definition it reaches."""
        return Program(self.fn, registered=self.registered)


@dataclass(frozen=True, kw_only=True)
class Prechecked:
    """The plans' ``calls``, those whose Definition the current proof backend's precheck accepts, the calls refused by
    which of its conditions (`REFUSED`), and each refused Definition's message."""

    calls: int
    accepted: int
    refused: Mapping[str, int]
    messages: Mapping[str, str]


#: the precheck's conditions (`interface.check_proof_block`), each a Definition refused on it
REFUSED: Mapping[str, str] = {
    "layout": "a port that is not whole 16-bit words of one leaf width",
    "rows": "more rows than a proof block holds",
    "small": "no row long enough to hold the sha512x3 range",
    "size": "rows alone past a Flock block's size",
}


def circuit(plans: Sequence[StepPlan], boundaries: Sequence[Boundary], regions: Sequence[Region], held: Held,
            *, check_advice: Callable[[int], None] | None = None) -> Emitted:
    """The program function of ``plans``, reading the registered ``regions``, with its replay blocks cut at
    ``boundaries``, its every body checked by the language's builder (`defs.Builder.finish`) before any coin. Refused
    ``circuit-malformed`` for a port its sources do not make, ``wiring-inexpressible`` for a read the language cannot
    state. If supplied, ``check_advice`` receives the exact input charge in bits before the body is built."""
    plans = sorted(plans, key=lambda p: p.step)
    blocks = replay_blocks(plans, boundaries)
    e = _Emitter(plans, {r.name: r for r in regions}, held)
    for p in plans:
        for launch in range(max(map(len, p.launches), default=0)):
            for rank, launches in enumerate(p.launches):
                for call in range(len(launches[launch].launch.calls) if launch < len(launches) else 0):
                    e.call(CallId(step=p.step, rank=rank, launch=launch, call=call))
    for p in plans:
        for request, emits in p.emits.items():
            e.emit([u for o in emits for u in e.produced(o)], f"step {p.step} request {request}'s tokens")
    return e.finish(blocks, check_advice)


def size(e: Emitted) -> tuple[int, int]:
    """The nodes of the program function's body and of every composite the emitter wrote, and the bytes of their
    canonical self-contained entries (PROTOCOL.md 4.7): the description the adapter states, the library's Definitions
    entered by id."""
    seen: dict[str, SpecializedDefinition] = {}
    todo = [e.fn]
    while todo:
        fn = todo.pop()
        if descriptor_id(fn) in seen:
            continue
        seen[descriptor_id(fn)] = fn
        todo += [n.fn for n in fn.body.nodes if isinstance(n.fn, SpecializedDefinition) and n.fn.defn.name.startswith(
            _OWN)]
    return (sum(len(f.body.nodes) for f in seen.values()),
            sum(len(codec.canonical_json(codec.definition_entry(f))) for f in seen.values()))


def prechecked(plans: Sequence[StepPlan]) -> Prechecked:
    """Each call's Definition held to the proof backend's precheck, which neither refuses nor changes the circuit."""
    seen: dict[int, Template] = {}
    calls = Counter(template(c, seen).tid for p in plans for launches in p.launches for x in launches for c in x.launch.calls)
    templates = {t.tid: t for t in seen.values()}
    refused: Counter[str] = Counter()
    messages = {}
    for tid, n in calls.items():
        if (why := _precheck(templates[tid])) is not None:
            refused[why[0]] += n
            messages[tid] = why[1]
    return Prechecked(calls=sum(calls.values()), accepted=sum(calls.values()) - sum(refused.values()),
                      refused=dict(sorted(refused.items())), messages=messages)


def _precheck(t: Template) -> tuple[str, str] | None:
    """The condition the precheck refuses ``t`` on and its message. A Definition of more than 2^K_MAX bits in or out is
    refused on ``size`` by `proof_block_k_log` alone: the precheck counts a port's leaves one by one."""
    if max(sum(t.inputs), sum(t.outputs)) > 1 << I.K_MAX:
        k = I.proof_block_k_log([b // 8 for b in t.inputs], [-(-b // 16) * 2 for b in t.outputs])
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


@cache
def bits(ty: Type) -> int:
    """``ty``'s bits, counted structurally."""
    if isinstance(ty, Value):
        return ty.w
    if isinstance(ty, Array):
        return ty.n * bits(ty.elem)
    if isinstance(ty, (Tuple, RecordType)):
        return sum(map(bits, field_types(ty)))
    raise TypeError(f"{ty!r} is no type of the circuit language")


def applications(call: Call) -> int:
    """How many times ``call`` applies its Definition: once a row of a per-row call, else once."""
    return len(call.rows) if call.per_row and call.rows is not None and len(call.rows) > 1 else 1


@dataclass(frozen=True)
class Template:
    """A bound Definition: ``params`` its input ports and ``types`` their types, ``inputs`` and ``outputs`` its ports'
    bits; ``ret`` its return, ``outs`` each output's index by a record's field names and ``o<j>``, ``otypes`` and
    ``starts`` each output's type and first leaf in ``ret``; ``elements`` each output's leaf width (None where its
    leaves have several), and ``fields`` each output's fields as (first bit, bits, leaf width): a tuple's, else the
    output whole."""

    fn: Any
    tid: str
    params: tuple[str, ...]
    types: tuple[Type, ...]
    inputs: tuple[int, ...]
    outputs: tuple[int, ...]
    ret: Type
    outs: Mapping[str, int]
    otypes: tuple[Type, ...]
    starts: tuple[int, ...]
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
        return j, 0, self.outputs[j], self.elements[j]


def template(call: Call, seen: dict[int, Template]) -> Template:
    """The template of ``call``'s bound Definition; `bind` returns one object a binding, which ``seen`` keeps alive."""
    fn = call.definition if isinstance(call.definition, PrimitiveDefinition) else \
        bind(cast(CompositeDefinition, call.definition), **call.statics)
    if (t := seen.get(id(fn))) is None:
        params, ret = fn.signature()
        fields = list(ret.fields) if isinstance(ret, RecordType) else [ret]
        out = tuple(f[1] if isinstance(f, tuple) else f for f in fields)
        names = {f"o{j}": j for j in range(len(out))} | {f[0]: j for j, f in enumerate(fields) if isinstance(f, tuple)}
        starts = field_starts(ret)[:-1] if isinstance(ret, RecordType) else (0,)
        t = seen[id(fn)] = Template(fn, descriptor_id(fn), tuple(p for p, _ in params), tuple(ty for _, ty in params),
                                     tuple(bits(ty) for _, ty in params), tuple(map(bits, out)), ret, names, out, starts,
                                     tuple(ty.homogeneous_width() for ty in out), tuple(map(_fields, out)))
    return t


def _fields(ty: Type) -> tuple[tuple[int, int, int | None], ...]:
    parts = list(ty.fields) if isinstance(ty, Tuple) else [ty]
    starts = [0]
    for f in parts:
        starts.append(starts[-1] + bits(f))
    return tuple((at, bits(f), f.homogeneous_width()) for at, f in zip(starts, parts))


def _column_bits(ty: Type, first: int, leaf: int | None) -> int | None:
    """The bits of one column of the output of type ``ty`` (its field from bit ``first``, a tuple's) that a column cut
    counts: a word of a row of words, whatever its leaves; else ``leaf``, the output's leaf width."""
    if isinstance(ty, Tuple):
        at = 0
        for f in ty.fields:
            if at == first:
                ty = f
                break
            at += bits(f)
    while isinstance(ty, Array) and isinstance(ty.elem, Array) and isinstance(ty.elem.elem, Array):
        ty = ty.elem
    if isinstance(ty, Array) and isinstance(ty.elem, Array) and ty.elem.homogeneous_width() == 1:
        return bits(ty.elem)
    return leaf


@cache
def _bit_starts(ty: Tuple | RecordType) -> tuple[int, ...]:
    out = [0]
    for f in field_types(ty):
        out.append(out[-1] + bits(f))
    return tuple(out)


def _locate(ty: Type, bit: int) -> tuple[int, int, int]:
    """The leaf of ``ty`` holding bit ``bit`` (its leaves' bits laid end to end), its width, and the bit's place in it."""
    if isinstance(ty, Value):
        return 0, ty.w, bit
    if isinstance(ty, Array):
        i, r = divmod(bit, bits(ty.elem))
        leaf, w, at = _locate(ty.elem, r)
        return i * ty.elem.leaves + leaf, w, at
    starts = _bit_starts(cast(Tuple, ty))
    i = bisect_left(starts, bit + 1) - 1
    leaf, w, at = _locate(field_types(cast(Tuple, ty))[i], bit - starts[i])
    return field_starts(cast(Tuple, ty))[i] + leaf, w, at


def _leaves(ty: Type, start: int, n: int) -> tuple[int, int, int] | None:
    """Bits ``start`` to ``start + n`` of ``ty`` as its leaves: the first, how many, and their one width; None where
    they cut a leaf or hold leaves of several widths."""
    if n <= 0 or start < 0 or start + n > bits(ty):
        return None
    first, w, at = _locate(ty, start)
    if at or n % w:
        return None
    count = n // w
    if range_widths(ty, first, first + count) != frozenset({w}):
        return None
    return first, count, w


def _part(ty: Type, lo: int, n: int) -> Type:
    """Leaves ``lo`` to ``lo + n`` of ``ty`` as a type: an array of one width, else a tuple of such runs."""
    if len(range_widths(ty, lo, lo + n)) == 1:
        return Array(n, Value(next(iter(range_widths(ty, lo, lo + n)))))
    runs: list[list[int]] = []
    for w in ty.leaf_widths()[lo:lo + n]:
        if runs and runs[-1][0] == w:
            runs[-1][1] += 1
        else:
            runs.append([w, 1])
    return Tuple(*(Array(k, Value(w)) for w, k in runs))


# A unit is one reference part a port reads: ``(kind, key, base, run, levels)``, leaf ``base`` of its source then the
# grid of ``run`` leaves repeated by ``levels`` ((count, stride), innermost first). Kind ``a``: the node of application
# ``key``, ``base`` within its output; ``s``: input slot ``key`` = (name, group), ``base`` within the group's leaves;
# ``c``: the constant ``key`` = (width, value).
Unit = tuple[str, Any, int, int, tuple[tuple[int, int], ...]]


def _count(u: Unit) -> int:
    return u[3] * prod(n for n, _ in u[4])


def _refs(space: str, idx: int, base: int, run: int, levels: tuple[tuple[int, int], ...]) -> Refs:
    return Affine(space, idx, base, run) if not levels else spell(run, [(space, idx, base, 1, levels)])


def _joined(parts: Sequence[Refs]) -> Refs:
    """Parts joined, consecutive equal grids a constant distance apart into one grid with an outer level."""
    flat: list[Refs] = []
    for p in parts:
        flat += getattr(p, "parts", None) or ([p] if p.count else [])
    out: list[Refs] = []
    i = 0
    while i < len(flat):
        run, lanes = as_grid(flat[i])
        j = i + 1
        if len(lanes) == 1 and flat[i].count == run * prod(r for r, _ in lanes[0][4]):
            s, x, b, e, lv = lanes[0]
            step = None
            while j < len(flat):
                r2, l2 = as_grid(flat[j])
                if len(l2) != 1 or r2 != run or flat[j].count != flat[i].count or l2[0][:2] != (s, x) or \
                        l2[0][3:] != (e, lv):
                    break
                d = l2[0][2] - b
                if step is None:
                    step = d
                if d != step * (j - i):
                    break
                j += 1
            if j - i > 1:
                out.append(spell(run, [(s, x, b, e, (*lv, (j - i, step)))]))
                i = j
                continue
        out.append(flat[i])
        i += 1
    return concat(out)


@dataclass(frozen=True)
class _Known:
    """One row of a port's value, of known bits: ``slices`` (source, first bit, bits, axes), a source an output
    ``('a', application, member, output index)`` or a constant ``('c', bits, value)``, or a whole region ``('r', name)``."""

    bits: int
    slices: tuple[tuple[tuple, int, int, tuple[tuple[int, int], ...]], ...]


@dataclass(frozen=True)
class _Rows:
    """``rows`` rows from row ``first`` of input slot ``slot`` in group ``group`` (of advice where None, its piece
    ``piece``'s own rows, holding ``choice`` where it is canonical), each as wide as the reading port leaves."""

    slot: str | None
    group: Any
    first: int
    rows: int
    piece: int
    choice: Advice | None = None


_Unit = _Known | _Rows


@dataclass
class _App:
    """One planned call: node ``n`` members (a batch where more than one), ``mapped`` whether each port is per row,
    ``ports[i][row]`` each port's units for each member (one where not mapped)."""

    cid: CallId
    t: Template
    n: int
    block: int
    layer: int | None
    mapped: tuple[bool, ...]
    ports: list[list[list[Unit]]]

    @property
    def out(self) -> Type:
        return Array(self.n, self.t.ret) if self.n > 1 else self.t.ret


@dataclass
class _Segment:
    """A step's launches of one layer (None outside the layers), every rank's: applications ``a0`` to ``a1``,
    ``index`` its place in the step."""

    step: int
    layer: int | None
    index: int
    a0: int
    a1: int
    kind: tuple = ()
    groups: list[list[int]] = field(default_factory=list)


@dataclass
class _Scan:
    """``reps`` iterations of ``period`` segments from ``first`` (indices into the emitter's segments): ``carry`` the
    (distance, application) outputs carried, ``exports`` the local applications the scan's Y holds."""

    first: int
    period: int
    reps: int
    carry: tuple[tuple[int, int], ...]
    exports: dict[int, int] = field(default_factory=dict)
    node: int = -1
    ycount: int = 0
    yoff: dict[int, int] = field(default_factory=dict)
    cleaves: int = 0
    local: dict[int, int] = field(default_factory=dict)


_OWN = "Vllm"
_LAYER = re.compile(r"(?<![^./])layers\.(\d+)\.")


class _Emitter:
    def __init__(self, plans: Sequence[StepPlan], regions: Mapping[str, Region], held: Held) -> None:
        self.plans, self.regions, self.held = {p.step: p for p in plans}, regions, held
        self.templates: dict[int, Template] = {}
        self.apps: list[_App] = []
        self.at: dict[CallId, int] = {}
        self.registered: set[str] = set()
        self.width: dict[str, int] = {}
        self.rowbits: dict[str, int] = {}
        self.extent: dict[str, dict[Any, int]] = {}
        self.positions: dict[tuple[int, int | None, str, int], list[int]] = {}
        self.emits: list[tuple[list[Unit], Type]] = []
        self.advice: dict[tuple[CallId, str, int], list[Chosen]] = {}
        self.region_of: dict[tuple[str, Any], str] = {}

    # -- the ports, as units ----------------------------------------------------------------------------------------

    def call(self, at: CallId) -> None:
        plan = self.plans[at.step]
        planned = plan.launches[at.rank][at.launch]
        call, sources = planned.launch.calls[at.call], planned.sources[at.call]
        t = template(call, self.templates)
        where = f"step {at.step} rank {at.rank} launch {at.launch} call {at.call} {t.tid}"
        if set(sources) != set(t.params):
            raise Refused("circuit-malformed", f"{where}: sources for {sorted(sources)}, ports {sorted(t.params)}")
        n = applications(call)
        a = len(self.apps)
        self.at[at] = a
        app = _App(at, t, n, plan.replay_block, planned.layer, (), [])
        self.apps.append(app)
        mapped: list[bool] = []
        for name, ty, size in zip(t.params, t.types, t.inputs):
            group = (at.step, planned.layer)
            place = call.inputs[name]
            per_row = n > 1 and (isinstance(place, Wired) or (isinstance(place, Argument) and place.rows is Rows.PER_TOKEN))
            pieces = [self.units(piece, k, plan.replay_block, f"{where} {name}", ty, planned.layer, whole=not per_row)
                      for k, piece in enumerate(sources[name])]
            if per_row:
                rows = [[r for u in units for r in _each_row(u)] for units in pieces]
                if sum(map(len, rows)) == n:
                    per = [[u] for units in rows for u in units]
                elif all(len(units) == n for units in rows):
                    per = [[units[r] for units in rows] for r in range(n)]
                else:
                    raise Refused("circuit-malformed", f"{where} {name}: pieces of {[len(u) for u in rows]} rows for "
                                                       f"{n} applications")
                mapped.append(True)
            else:
                per = [[u for units in pieces for u in units]]
                mapped.append(False)
            app.ports.append([self.port(units, ty, size, f"{where} {name}", group, (at, name)) for units in per])
        app.mapped = tuple(mapped)

    def emit(self, units: Sequence[_Unit], where: str) -> None:
        """A designated output: ``units``, each its producer's leaves."""
        out: list[Unit] = []
        types: list[Type] = []
        for u in units:
            assert isinstance(u, _Known)
            for src, start, n, axes in u.slices:
                _, a, member, j = src
                app = self.apps[a]
                ty = app.t.otypes[j]
                got = _leaves(ty, start, n)
                if got is None or axes:
                    raise Refused("wiring-inexpressible", f"{where}: bits {start} to {start + n} of an output")
                first, count, _w = got
                out.append(("a", a, member * app.t.ret.leaves + app.t.starts[j] + first, count, ()))
                types.append(_part(ty, first, count))
        self.emits.append((out, Tuple(*types)))

    def port(self, units: Sequence[_Unit], ty: Type, size: int, where: str, group: Any, key: tuple[CallId, str]
             ) -> list[Unit]:
        """``units`` as the leaves of a port of type ``ty`` (``size`` bits), each row of a slot as wide as the bits the
        known rows leave; each canonical advised piece's leaves into ``advice`` under ``key`` and its index."""
        known = sum(u.bits for u in units if isinstance(u, _Known))
        unknown = sum(u.rows for u in units if isinstance(u, _Rows))
        width = 0
        if unknown:
            if (size - known) % unknown or size <= known:
                raise Refused("circuit-malformed", f"{where}: {unknown} rows of no stated width beside {known} bits do "
                                                   f"not make its {size}")
            width = (size - known) // unknown
        elif known != size:
            raise Refused("circuit-malformed", f"{where}: {known} bits, the port's {size}")
        out: list[Unit] = []
        at = 0
        for u in units:
            if isinstance(u, _Known):
                for src, start, n, axes in u.slices:
                    total = n * prod(c for c, _ in axes)
                    got = _leaves(ty, at, total)
                    if got is None:
                        raise Refused("wiring-inexpressible", f"{where}: bits {at} to {at + total} are no whole leaves "
                                                              "of one width")
                    w = got[2]
                    if src[0] == "c" and src[1] > w and src[1] % w == 0:
                        # a constant word wider than the port's leaves is its leaves, low first
                        out += [("c", (w, src[2] >> i & (1 << w) - 1), 0, 1, ()) for i in range(0, src[1], w)]
                    else:
                        out.append(self.leaf(src, start, n, axes, w, where))
                    at += total
                continue
            n = u.rows * width
            got = _leaves(ty, at, n)
            if got is None:
                raise Refused("wiring-inexpressible", f"{where}: bits {at} to {at + n} are no whole leaves of one width")
            slot, g, first = u.slot, u.group, u.first * width
            if slot is None:
                slot, g = f"advice/{got[2]}", group
                held = self.extent.setdefault(slot, {})
                first = held.get(g, 0)
                held[g] = first + n
                if u.choice is not None:
                    if not 0 <= u.choice.leaf < 1 << got[2]:
                        raise Refused("circuit-malformed", f"{where}: advice of {got[2]}-bit leaves chosen as "
                                                           f"{u.choice.leaf}")
                    self.advice.setdefault((*key, u.piece), []).append(Chosen(leaf=u.choice.leaf, width=got[2],
                                                                              count=got[1]))
            elif slot not in self.registered:
                if self.rowbits.setdefault(slot, width) != width:
                    raise Refused("circuit-malformed", f"{where}: {slot} read in rows of {width} bits and of "
                                                       f"{self.rowbits[slot]}")
                held = self.extent.setdefault(slot, {})
                held[g] = self.held.prompts[u.piece] * width if slot.startswith("prompt/") else \
                    max(held.get(g, 0), first + n)
            out.append(self.slot(slot, g, first, n, got[2], where))
            at += n
        return out

    def leaf(self, src: tuple, start: int, n: int, axes: tuple[tuple[int, int], ...], w: int, where: str) -> Unit:
        """One known slice as a unit of leaves of width ``w``."""
        if src[0] == "c":
            if src[1] != w:
                raise Refused("wiring-inexpressible", f"{where}: a {src[1]}-bit constant read as a {w}-bit leaf")
            return "c", (w, src[2]), 0, 1, axes
        if src[0] == "r":
            return self.slot(src[1], src[2], start, n, w, where)
        _, a, member, j = src
        app = self.apps[a]
        got = _leaves(app.t.otypes[j], start, n)
        if got is None or got[2] != w or any(d % w for _, d in axes):
            raise Refused("wiring-inexpressible", f"{where}: bits {start} to {start + n} of {app.t.tid}'s output {j} "
                                                  f"read as {w}-bit leaves")
        first = member * app.t.ret.leaves + app.t.starts[j] + got[0]
        return "a", a, first, got[1], tuple((c, d // w) for c, d in axes)

    def slot(self, name: str, group: Any, start: int, n: int, w: int, where: str) -> Unit:
        """Bits ``start`` to ``start + n`` of input slot ``name``'s group ``group``, read at width ``w``."""
        if self.width.setdefault(name, w) != w:
            raise Refused("wiring-inexpressible", f"{where}: {name} read as {w}-bit leaves and as {self.width[name]}-bit "
                                                  "ones; an input node is read at one width")
        if start % w or n % w:
            raise Refused("wiring-inexpressible", f"{where}: {name} bits {start} to {start + n} cut its {w}-bit leaves")
        return "s", (name, group), start // w, n // w, ()

    def group(self, region: str) -> Any:
        found = _LAYER.search(region)
        return int(found[1]) if found else None

    def units(self, piece: Source, k: int, block: int, where: str, ty: Type, layer: int | None,
              *, whole: bool = False) -> list[_Unit]:
        """The rows of ``piece``, the ``k``th of a port of type ``ty`` read in replay block ``block``."""
        if isinstance(piece, ZeroPad):
            width = ty.homogeneous_width()
            if width is None or not ty.leaves:
                raise Refused("wiring-inexpressible", f"{where}: zero padding needs leaves of one width")
            # Broadcast one constant leaf using a zero stride, even for millions of pad bits.
            axes = ((ty.leaves, 0),)
            return [_Known(bits(ty), ((("c", width, 0), 0, width, axes),))]
        if isinstance(piece, Output):
            return self.produced(piece, whole=whole)
        if isinstance(piece, Constant):
            return [_Known(piece.bits, ((("c", piece.bits, w), 0, piece.bits, ()),)) for w in piece.words]
        if isinstance(piece, Advised):
            return [_Rows(None, None, 0, piece.rows, k, piece.choice)]
        if isinstance(piece, Tokens):
            if piece.request not in self.held.prompts:
                raise Refused("circuit-malformed", f"{where}: the prompt of request {piece.request}, which never arrived")
            return [_Rows(f"prompt/{piece.request}", None, piece.rows.start, piece.rows.stop - piece.rows.start,
                          piece.request)]
        if isinstance(piece, Weights):
            return self.registered_read(piece, k, where, ty)
        return self.carried(piece, k, block, where)

    def registered_read(self, piece: Weights, k: int, where: str, ty: Type) -> list[_Unit]:
        """Refused ``wiring-inexpressible`` for a region read whole at another leaf width and bit length: its values
        converted, which no reference states."""
        region = self.regions.get(piece.region)
        if region is None:
            raise Refused("parameter-unmapped", f"{piece.region} is no region of the registered weights")
        size, leaf = bits(ty), ty.homogeneous_width()
        total = region.leaves * region.leaf_bits
        if piece.rows is None and leaf not in (None, region.leaf_bits) and size != total:
            raise Refused("wiring-inexpressible", f"{where}: {region.name}'s {region.leaf_bits}-bit leaves read as "
                                                  f"{leaf}-bit ones, a conversion")
        name = _LAYER.sub("layers.*.", region.name, count=1)
        group = self.group(region.name)
        held = self.extent.setdefault(name, {})
        if held.setdefault(group, total) != total:
            raise Refused("circuit-malformed", f"{where}: {region.name} is stated twice")
        self.registered.add(name)
        self.region_of[name, group] = region.name
        if piece.rows is None:
            return [_Known(total, ((("r", name, group), 0, total, ()),))]
        return [_Rows(name, group, piece.rows.start, piece.rows.stop - piece.rows.start, k)]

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
        return [_Rows(f"prior/r{piece.rank}/{piece.cache}/{piece.request}", piece.layer, start, stop - start, k)]

    def produced(self, piece: Output, *, whole: bool = False) -> list[_Unit]:
        """``piece``'s rows: a member's output each, a per-row call's; a row of the one, a call's over rows."""
        c = piece.call
        plan = self.plans.get(c.step)
        launches = plan.launches[c.rank] if plan is not None and 0 <= c.rank < len(plan.launches) else ()
        calls = launches[c.launch].launch.calls if 0 <= c.launch < len(launches) else ()
        if not 0 <= c.call < len(calls) or c not in self.at:
            raise Refused("circuit-malformed", f"{c} {piece.port}: no planned call before its reader")
        call = calls[c.call]
        t = template(call, self.templates)
        out = t.out(call, piece.port)
        if out is None:
            raise Refused("circuit-malformed", f"{c} {piece.port}: no output of {t.tid}")
        j, first, size, e = out
        e = _column_bits(t.otypes[j], first, e)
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
        a = self.at[c]
        # A whole-port reader can use one grid for a contiguous span of full rows.
        # Keep mapped ports, designated emissions and column cuts on the row path.
        # A wider slice must never make an individual row that cuts a leaf legal.
        if whole and piece.columns is None and len(rows) > 1:
            width = t.otypes[j].homogeneous_width()
            if width and row % width == 0:
                count = row * len(rows)
                if apps == 1:
                    source = ("a", a, 0, j)
                    return [_Known(count, ((source, first + rows.start * row, count, ()),))]
                source = ("a", a, rows.start, j)
                levels = ((len(rows), t.ret.leaves * width),)
                return [_Known(count, ((source, first, row, levels),))]
        units: list[_Unit] = []
        for r in rows:
            source = ("a", a, r if apps > 1 else 0, j)
            start = first + (0 if apps > 1 else r * row)
            if piece.columns is None:
                units.append(_Known(row, ((source, start, row, ()),)))
                continue
            cut = piece.columns
            if e is None:
                raise Refused("circuit-malformed", f"{c} {piece.port}: a column cut of leaves of several widths")
            axes = ((cut.count, cut.stride * e),) if cut.count > 1 else ()
            units.append(_Known(cut.width * cut.count * e, ((source, start + cut.offset * e, cut.width * e, axes),)))
        return units

    # -- the structure: segments, and scans over runs of equal ones --------------------------------------------------

    def finish(self, blocks: tuple[ReplayBlock, ...], check_advice: Callable[[int], None] | None) -> Emitted:
        self.base = {name: self.bases(name) for name in self.extent}
        # Every port is known. Charge exactly the inputs the program will use,
        # before building any of its potentially expensive definition bodies.
        names = sorted(self.extent)
        inputs = tuple(self.input(i, name) for i, name in enumerate(names))
        if check_advice is not None:
            check_advice(_advice_bits(inputs))
        self.segments = self.segment()
        self.seg_of = [0] * len(self.apps)
        for k, s in enumerate(self.segments):
            for a in range(s.a0, s.a1):
                self.seg_of[a] = k
        self.offset = [0] * len(self.apps)
        for s in self.segments:
            s.kind = tuple(self.canonical(a, s) for a in range(s.a0, s.a1))
            s.groups = self.fuse(s)
        self.scans = self.find_scans()
        self.in_scan: dict[int, tuple[_Scan, int, int]] = {}
        for sc in self.scans:
            for m in range(sc.reps):
                q = 0
                for i in range(sc.period):
                    s = self.segments[sc.first + m * sc.period + i]
                    for a in range(s.a0, s.a1):
                        self.in_scan[a] = (sc, m, q)
                        q += 1
        self.mark_exports()
        self.params = {name: i for i, name in enumerate(names)}
        ptypes = tuple((name, Array(sum(self.extent[name].values()) // self.width[name], Value(self.width[name])))
                       for name in names)
        ret = Tuple(*(ty for _, ty in self.emits))
        self.paths: list[list[tuple[tuple[int, int], ...]]] = [[] for _ in self.apps]
        self.definitions: dict[str, tuple[SpecializedDefinition, dict[int, int]]] = {}
        fn = bind(CompositeDefinition(f"{_OWN}Epoch", 1, (), lambda S: (ptypes, ret), self.root, register=False))
        try:
            fn.body  # noqa: B018 -- the language's builder checks every body as it builds it
        except (TypeError, ValueError) as e:
            raise Refused("circuit-malformed", str(e)) from e
        out = []
        for a, app in enumerate(self.apps):
            for m, path in enumerate(self.paths[a]):
                out.append(Application(path, app.cid, m, app.block, app.t.tid))
        return Emitted(fn=fn, registered=tuple(n for n in names if n in self.registered), replay_blocks=blocks,
                       applications=tuple(out), advice={k: tuple(v) for k, v in self.advice.items()},
                       inputs=inputs)

    def input(self, index: int, name: str) -> Input:
        role = "registration" if name in self.registered else name.split("/", 1)[0]
        if role not in ("registration", "prompt", "prior", "advice"):
            raise Refused("circuit-malformed", f"{name} is an input of no role")
        w = self.width[name]
        parts = tuple(Part(group=g, first=first, leaves=self.extent[name][g] // w, region=self.region_of.get((name, g)))
                      for g, first in self.base[name].items())
        return Input(index=index, name=name, role=cast(Role, role), width=w, bits=sum(self.extent[name].values()),
                     parts=parts)

    def bases(self, name: str) -> dict[Any, int]:
        """Each group's first leaf in slot ``name``: the groups in step and layer order."""
        w = self.width.get(name)
        if w is None:
            raise Refused("circuit-malformed", f"{name} is read at no width")
        at, out = 0, {}
        for g in sorted(self.extent[name], key=_order):
            if self.extent[name][g] % w:
                raise Refused("wiring-inexpressible", f"{name}: {self.extent[name][g]} bits are no whole {w}-bit leaves")
            out[g] = at
            at += self.extent[name][g] // w
        return out

    def segment(self) -> list[_Segment]:
        out: list[_Segment] = []
        for a, app in enumerate(self.apps):
            last = out[-1] if out else None
            if last is None or last.step != app.cid.step or last.layer != app.layer:
                index = last.index + 1 if last is not None and last.step == app.cid.step else 0
                out.append(_Segment(app.cid.step, app.layer, index, a, a + 1))
            else:
                last.a1 = a + 1
        return out

    def key(self, u: Unit, s: _Segment) -> tuple:
        """``u`` read in segment ``s``, relative to it: what is equal in equal layers."""
        kind, key, base, run, levels = u
        if kind == "a":
            p = self.segments[self.seg_of[key]]
            if p is s:
                return "L", key - s.a0, base, run, levels
            if p.step == s.step:
                return "S", s.index - p.index, key - p.a0, base, run, levels
            layer = p.layer - s.layer if p.layer is not None and s.layer is not None else ("at", p.index)
            return "X", s.step - p.step, layer, key - p.a0, base, run, levels
        if kind == "s":
            name, g = key
            own = g == ((s.step, s.layer) if isinstance(g, tuple) else s.layer)
            return "s", name, "own" if own else g, base, run, levels
        return "c", key, levels

    def canonical(self, a: int, s: _Segment) -> tuple:
        app = self.apps[a]
        return (app.cid.launch - self.apps[s.a0].cid.launch, app.cid.rank, app.t.tid, app.n, app.mapped,
                tuple(tuple(tuple(self.key(u, s) for u in row) for row in port) for port in app.ports))

    def fuse(self, s: _Segment) -> list[list[int]]:
        """Segment ``s``'s nodes: within each launch and rank, the calls of one Definition and one depth of the
        launch's own dataflow, each over one row, one batch node; every other call a node of its own."""
        out: list[list[int]] = []
        a = s.a0
        while a < s.a1:
            b = a
            while b < s.a1 and (self.apps[b].cid.launch, self.apps[b].cid.rank) == (self.apps[a].cid.launch,
                                                                                  self.apps[a].cid.rank):
                b += 1
            depth: dict[int, int] = {}
            groups: dict[tuple, list[int]] = {}
            for x in range(a, b):
                app = self.apps[x]
                depth[x] = 1 + max((depth[u[1]] for port in app.ports for row in port for u in row
                                    if u[0] == "a" and u[1] in depth), default=-1)
                key = (depth[x], app.t.tid) if app.n == 1 else (depth[x], x)
                groups.setdefault(key, []).append(x)
            for g in sorted(groups.values(), key=lambda g: (depth[g[0]], g[0])):
                if len(g) > 1:
                    for pos, x in enumerate(g):
                        self.offset[x] = pos * self.apps[x].t.ret.leaves
                out.append(g)
            a = b
        return out

    def find_scans(self) -> list[_Scan]:
        out: list[_Scan] = []
        by_step: dict[int, list[int]] = {}
        for k, s in enumerate(self.segments):
            by_step.setdefault(s.step, []).append(k)
        ids: dict[tuple, int] = {}
        for ks in by_step.values():
            kinds = [ids.setdefault(self.segments[k].kind, len(ids)) for k in ks]
            i = 0
            while i < len(ks):
                best: tuple[int, int] | None = None
                for p in range(1, (len(ks) - i) // 2 + 1):
                    r = 1
                    while i + (r + 1) * p <= len(ks) and kinds[i + r * p:i + (r + 1) * p] == kinds[i:i + p]:
                        r += 1
                    if r > 1 and (best is None or r * p > best[0] * best[1]):
                        best = (r, p)
                scan = None if best is None else self.scannable(ks[i], best[1], best[0])
                if scan is None:
                    i += 1
                    continue
                out.append(scan)
                i += scan.period * scan.reps
        return out

    def scannable(self, first: int, period: int, reps: int) -> _Scan | None:
        """The scan of ``reps`` iterations of ``period`` segments from ``first``, where its carry is stateable: every
        output an iteration reads of an earlier segment is one the iteration before it, or the segments before the
        run, made, of one type."""
        segs = self.segments[first:first + period]
        carry: set[tuple[int, int]] = set()
        for i, s in enumerate(segs):
            for key in (k for app in s.kind for port in app[-1] for row in port for k in row):
                if key[0] == "S" and key[1] > i:
                    carry.add((key[1] - i, key[2]))
        todo = list(carry)
        while todo:
            e, rel = todo.pop()
            if e > period and (e - period, rel) not in carry:
                carry.add((e - period, rel))
                todo.append((e - period, rel))
        for e, rel in carry:
            before = first - e
            if before < 0 or self.segments[before].step != segs[0].step:
                return None
            b = self.segments[before]
            if rel >= b.a1 - b.a0:
                return None
            ty = self.apps[b.a0 + rel].out
            if e <= period:
                last = segs[period - e]
                if rel >= last.a1 - last.a0 or self.apps[last.a0 + rel].out != ty:
                    return None
        return _Scan(first, period, reps, tuple(sorted(carry)))

    def mark_exports(self) -> None:
        """Each scan's Y: the local applications read from outside it."""
        def read(a: int) -> None:
            if a in self.in_scan:
                sc, _, q = self.in_scan[a]
                sc.exports.setdefault(q, len(sc.exports))

        for a, app in enumerate(self.apps):
            mine = self.in_scan.get(a)
            for port in app.ports:
                for row in port:
                    for u in row:
                        if u[0] == "a" and (mine is None or self.in_scan.get(u[1], (None,))[0] is not mine[0]):
                            read(u[1])
        for sc in self.scans:
            for e, rel in sc.carry:
                read(self.segments[sc.first - e].a0 + rel)
        for units, _ in self.emits:
            for u in units:
                read(u[1])
        for sc in self.scans:
            sc.exports = dict(sorted(sc.exports.items()))

    # -- the bodies --------------------------------------------------------------------------------------------------

    def root(self, B: Builder, S: Any, *params: Coll) -> Coll:
        """The program function's body; built again where the Program lowers its parameters to input nodes ahead of it,
        so a path counts one input node a parameter ahead of the body's own nodes."""
        consts: dict[tuple[int, int], int] = {}
        self.node_of: dict[int, int] = {}
        self.inputs = [p.refs for p in params]
        shift = len(params) - len(B.nodes)
        scans = {sc.first: sc for sc in self.scans}
        k = 0
        while k < len(self.segments):
            sc = scans.get(k)
            if sc is None:
                for g in self.segments[k].groups:
                    node = self.place(B, g, lambda a, pi, r, ui, u: self.outer(u, B, consts))
                    for pos, a in enumerate(g):
                        self.node_of[a] = node
                        self.paths[a] = [((node + shift, pos + m),) for m in range(self.apps[a].n)]
                k += 1
                continue
            self.scan(B, sc, consts, shift)
            k += sc.period * sc.reps
        parts = [Coll(ty, _joined([self.outer(u, B, consts) for u in units])) for units, ty in self.emits]
        return Coll(Tuple(*(p.type for p in parts)), _joined([p.refs for p in parts]))

    def place(self, B: Builder, group: Sequence[int], resolve: Any) -> int:
        """The node of ``group``, applications of one Definition (a batch of them where several), each unit they read
        resolved by ``resolve(application, port, row, unit index, unit)``; its index."""
        app = self.apps[group[0]]
        args, axes = [], []
        for pi, (ty, mapped) in enumerate(zip(app.t.types, app.mapped)):
            rows = [_joined([resolve(a, pi, r, ui, u) for ui, u in enumerate(row)])
                    for a in group for r, row in enumerate(self.apps[a].ports[pi])]
            if len(group) > 1 and not all(_same(x, rows[0]) for x in rows):
                mapped = True
            args.append(Coll(Array(len(rows), ty), _joined(rows)) if mapped else Coll(ty, rows[0]))
            axes.append(0 if mapped else None)
        n = app.n * len(group)
        if n > 1:
            B.batch(app.t.fn, *args, axes=axes, n=n)
        else:
            B.call(app.t.fn, *args)
        return len(B.nodes) - 1

    def const(self, B: Builder, u: Unit, consts: dict[tuple[int, int], int]) -> Refs:
        _, key, base, run, levels = u
        if key not in consts:
            B.call(const(*key))
            consts[key] = len(B.nodes) - 1
        return _refs("n", consts[key], base, run, levels)

    def outer(self, u: Unit, B: Builder, consts: dict[tuple[int, int], int]) -> Refs:
        """``u`` in the root's body."""
        kind, key, base, run, levels = u
        if kind == "c":
            return self.const(B, u, consts)
        if kind == "s":
            p = self.inputs[self.params[key[0]]]
            assert isinstance(p, Affine), p
            return _refs(p.space, p.idx, p.base + self.base[key[0]][key[1]] + base, run, levels)
        if key in self.in_scan:
            sc, m, q = self.in_scan[key]
            return _refs("n", sc.node, sc.cleaves + m * sc.ycount + sc.yoff[q] + base, run, levels)
        return _refs("n", self.node_of[key], base + self.offset[key], run, levels)

    def where(self, sc: _Scan, i: int, s: _Segment, u: Unit) -> tuple[str, Any]:
        """How ``u``, read in segment ``s``, the ``i``th of ``sc``'s first iteration, reaches the scan's step: a
        constant, a node of the iteration, a carried output, or a parameter."""
        if u[0] == "c":
            return "c", None
        if u[0] == "a":
            g = self.seg_of[u[1]]
            if sc.first <= g <= sc.first + i:
                return "n", u[1]
            p = self.segments[g]
            if p.step == s.step and g < sc.first:
                return "carry", (s.index - p.index - i, u[1] - p.a0)
        return "x", self.key(u, s)

    def scan(self, B: Builder, sc: _Scan, consts: dict[tuple[int, int], int], inputs: int) -> None:
        """``sc``'s step Definition, and its scan node with its init, xs and shared arguments."""
        segs = self.segments[sc.first:sc.first + sc.period]
        apps = [[a for s in self.segments[sc.first + m * sc.period:sc.first + (m + 1) * sc.period]
                 for a in range(s.a0, s.a1)] for m in range(sc.reps)]
        first = {a: q for q, a in enumerate(apps[0])}
        cin = [self.apps[self.segments[sc.first - e].a0 + rel].out for e, rel in sc.carry]
        carry_t = Tuple(*cin)
        cat, at = {}, 0
        for c, ty in zip(sc.carry, cin):
            cat[c] = at
            at += ty.leaves
        params: dict[tuple, int] = {}
        ptypes: list[Type] = []
        reads: dict[tuple[int, int, int, int], tuple[str, Any]] = {}
        xs: list[list[Refs]] = []
        for q, a in enumerate(apps[0]):
            s = self.segments[self.seg_of[a]]
            i = s.index - segs[0].index
            for pi, (ty, port) in enumerate(zip(self.apps[a].t.types, self.apps[a].ports)):
                for r, row in enumerate(port):
                    at = 0
                    for ui, u in enumerate(row):
                        how = self.where(sc, i, s, u)
                        if how[0] == "x":
                            if how[1] not in params:
                                params[how[1]] = len(ptypes)
                                ptypes.append(_part(ty, at, _count(u)))
                                xs.append([self.outer(self.apps[it[q]].ports[pi][r][ui], B, consts) for it in apps])
                            how = ("x", params[how[1]])
                        reads[q, pi, r, ui] = how
                        at += _count(u)
        shared = [all(_same(x, refs[0]) for x in refs) for refs in xs]
        order = [p for p in range(len(ptypes)) if not shared[p]] + [p for p in range(len(ptypes)) if shared[p]]
        slot = {p: 1 + k for k, p in enumerate(order)}
        exported = list(sc.exports)
        ytypes = [self.apps[apps[0][q]].out for q in exported]
        sc.yoff, at = {}, 0
        for q, ty in zip(exported, ytypes):
            sc.yoff[q] = at
            at += ty.leaves
        sc.ycount, sc.cleaves = at, carry_t.leaves
        sig = (("carry", carry_t), *((f"x{k}", ptypes[p]) for k, p in enumerate(order)))
        ret = Tuple(carry_t, Tuple(*ytypes))
        period = sc.period
        nodes: dict[int, int] = {}
        groups = [g for s in segs for g in s.groups]

        def body(Bs: Builder, S: Any, *args: Coll) -> Coll:
            mine: dict[tuple[int, int], int] = {}

            def resolve(a: int, pi: int, r: int, ui: int, u: Unit) -> Refs:
                how, what = reads[first[a], pi, r, ui]
                _, _, base, run, levels = u
                if how == "c":
                    return self.const(Bs, u, mine)
                if how == "n":
                    return _refs("n", nodes[first[what]], base + self.offset[what], run, levels)
                if how == "carry":
                    return _refs("p", 0, cat[what] + base, run, levels)
                return Affine("p", slot[what], 0, ptypes[what].leaves)

            for g in groups:
                node = self.place(Bs, g, resolve)
                for a in g:
                    nodes[first[a]] = node
            outs: list[Refs] = []
            for (e, rel), ty in zip(sc.carry, cin):
                if e <= period:
                    a = segs[period - e].a0 + rel
                    outs.append(Affine("n", nodes[first[a]], self.offset[a], ty.leaves))
                else:
                    outs.append(Affine("p", 0, cat[(e - period, rel)], ty.leaves))
            ys: list[Refs] = [Affine("n", nodes[q], self.offset[apps[0][q]], ty.leaves) for q, ty in zip(exported, ytypes)]
            return Coll(ret, _joined(outs + ys))

        ident = hashlib.sha512(repr((tuple(s.kind for s in segs), sc.carry, tuple(order), tuple(shared),
                                     tuple(exported), sig)).encode()).hexdigest()[:16]
        if ident not in self.definitions:
            step = bind(CompositeDefinition(f"{_OWN}Layers{ident}", 1, (), lambda S: (sig, ret), body, register=False))
            try:
                step.body  # noqa: B018 -- the language's builder checks the body as it builds it
            except (TypeError, ValueError) as e:
                raise Refused("circuit-malformed", f"{step.id}: {e}") from e
            self.definitions[ident] = step, dict(nodes)
        step, local = self.definitions[ident]
        init = Coll(carry_t, _joined([self.outer(("a", self.segments[sc.first - e].a0 + rel, 0, ty.leaves, ()), B,
                                                 consts) for (e, rel), ty in zip(sc.carry, cin)]))
        xargs = [Coll(Array(sc.reps, ptypes[p]), _joined([x for x in xs[p]])) for p in order if not shared[p]]
        sargs = [Coll(ptypes[p], xs[p][0]) for p in order if shared[p]]
        B.scan(step, init, xargs, sargs, n=sc.reps)
        sc.node = len(B.nodes) - 1
        for m, it in enumerate(apps):
            for q, a in enumerate(it):
                pos = self.offset[a] // self.apps[a].t.ret.leaves if self.apps[a].t.ret.leaves else 0
                self.paths[a] = [((sc.node + inputs, m), (local[q], pos + r)) for r in range(self.apps[a].n)]


def _same(a: Refs, b: Refs) -> bool:
    return a.count == b.count and a.to_json() == b.to_json()


def _order(g: Any) -> tuple:
    if isinstance(g, tuple):
        return (g[0], -1 if g[1] is None else g[1])
    return (-1, -1 if g is None else g)


def _each_row(u: _Unit) -> list[_Unit]:
    return [u] if isinstance(u, _Known) else [_Rows(u.slot, u.group, u.first + i, 1, u.piece, u.choice)
                                              for i in range(u.rows)]
