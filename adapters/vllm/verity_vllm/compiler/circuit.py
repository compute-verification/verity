"""The plans of an epoch to Core's circuit: templates, wires, the registered regions, and the two levels of blocks."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from verity.circuits.codec import canonical_json, descriptor_id
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.types import RecordType
from verity.commitments.periods import interface as I
from verity.commitments.periods.interface import Circuit
from verity.commitments.rowleaf import SCHEMA_HM96_SHA512_ROW_V2

from ..advice import Boundary
from ..errors import Refused
from ..kernels.kernel import Call
from ..model.weights import Region
from .plan import Advised, CallId, Carried, Constant, Output, Source, StepPlan, Tokens, Weights


@dataclass(frozen=True, kw_only=True)
class ReplayBlock:
    """The first level: the steps ``steps`` the second engine replays from the KV state copied out at boundary
    ``boundary``."""

    boundary: int
    steps: range


@dataclass(frozen=True, kw_only=True)
class Instance:
    """The second level: call ``call`` of launch ``launch`` on rank ``rank`` in step ``step``, which is unit ``unit``
    of the circuit's template ``template`` (its Definition's descriptor id): one proof block."""

    template: str
    unit: int
    replay_block: int
    step: int
    rank: int
    launch: int
    call: int


@dataclass(frozen=True, kw_only=True)
class Emitted:
    """The circuit with its blocks: ``instances`` in the order of the circuit's units, template by template."""

    circuit: Circuit
    replay_blocks: tuple[ReplayBlock, ...]
    instances: tuple[Instance, ...]


#: what Core's circuit cannot state, each a kind `circuit` counts before it refuses
INEXPRESSIBLE: Mapping[str, str] = {
    "carried": "a value from before the replay block: the KV state at its boundary, or an output of an earlier block",
    "peer": "registered weights another rank holds",
    "partial": "a part of another call's output, or outputs whose rows do not tile the port in equal whole rows",
    "registered-width": "a region read by a port of another leaf width or another length, or by rows of two widths",
    "registered-rows": "rows of a region read in several runs, or a run not at a multiple of its own length",
    "mixed": "a port whose pieces come from sources of different kinds",
    "unfilled": "a port with no source, a source for no port of the Definition, or an output of no planned call",
    "width": "advice or constants whose bits are not the port's",
    "cut": "a port read as different numbers of rows by calls of one template",
    "layout": "a Definition whose ports are not whole 16-bit words of one leaf width",
    "proof-block": "a template whose proof block Flock's composer refuses",
}


@dataclass(frozen=True)
class _Template:
    """``outs`` names each output port's row, ``o<j>``: by that name or a record's field's; a single output by any name."""

    fn: Any
    tid: str
    layout: I.RowLayout | None
    outs: Mapping[str, str]

    def out(self, port: str) -> str | None:
        return "o0" if self.layout is not None and len(self.layout.outs) == 1 else self.outs.get(port)


@dataclass(frozen=True)
class _Port:
    """An input port: its 16-bit words, its leaves' width in bits and its outer length, which a cut divides."""

    name: str
    words: int
    width: int
    outer: int


@dataclass(frozen=True)
class _Unit:
    """``rows`` the launch rows the call computes, None for a call over whole values."""

    template: _Template
    rank: int
    local: int
    replay_block: int
    rows: int | None


@dataclass(frozen=True, kw_only=True)
class Expressible:
    """How much of the plans Core's circuit states: ``inexpressible`` counts each form of `INEXPRESSIBLE` (port reads,
    or calls for ``layout``, ``unfilled`` and ``proof-block``); a call is expressible where nothing of it is counted."""

    calls: int
    expressible_calls: int
    port_reads: int
    inexpressible: Mapping[str, int]


def circuit(name: str, plans: Sequence[StepPlan], boundaries: Sequence[Boundary], regions: Sequence[Region]) -> Emitted:
    """Core's circuit of ``plans``, its registered reads from ``regions`` and its replay blocks cut at ``boundaries``.
    Refused ``wiring-inexpressible`` with the count of each form Core cannot state (`expressible`), before any coin."""
    plans = sorted(plans, key=lambda p: p.step)
    blocks = replay_blocks(plans, boundaries)
    units, counts, w = _wiring(plans, regions)
    if w.refused:
        raise Refused("wiring-inexpressible", "; ".join(f"{k}: {n}, first {w.first[k]}"
                                                     for k, n in sorted(w.refused.items())))
    return _assemble(name, plans, blocks, units, counts, w)


def expressible(plans: Sequence[StepPlan], regions: Sequence[Region]) -> Expressible:
    """What `circuit` counts of ``plans`` before it refuses."""
    units, _, w = _wiring(sorted(plans, key=lambda p: p.step), regions)
    return Expressible(calls=len(units), expressible_calls=len(units) - len(w.bad), port_reads=w.port_reads,
                       inexpressible=dict(sorted(w.refused.items())))


def _wiring(plans: Sequence[StepPlan], regions: Sequence[Region]
            ) -> tuple[dict[CallId, _Unit], Counter[tuple[str, int]], _Wiring]:
    templates: dict[int, _Template] = {}
    units: dict[CallId, _Unit] = {}
    counts: Counter[tuple[str, int]] = Counter()
    for p in plans:
        for rank, launches in enumerate(p.launches):
            for li, planned in enumerate(launches):
                for ci, call in enumerate(planned.launch.calls):
                    t = _template(call, templates)
                    units[CallId(step=p.step, rank=rank, launch=li, call=ci)] = _Unit(
                        t, rank, counts[t.tid, rank], p.replay_block, None if call.rows is None else len(call.rows))
                    counts[t.tid, rank] += 1
    w = _Wiring(units, {r.name: r for r in regions})
    for p in plans:
        for rank, launches in enumerate(p.launches):
            for li, planned in enumerate(launches):
                for ci, sources in enumerate(planned.sources):
                    w.call(CallId(step=p.step, rank=rank, launch=li, call=ci), sources)
    for t in {u.template.tid: u.template for u in units.values()}.values():
        try:
            if t.layout is not None:
                I.check_proof_block(t.fn, w.cuts.get(t.tid))
        except ValueError:
            w.refuse("proof-block", sum(n for (tid, _), n in counts.items() if tid == t.tid), t.tid)
            w.bad.update(at for at, u in units.items() if u.template.tid == t.tid)
    return units, counts, w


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


def _template(call: Call, seen: dict[int, _Template]) -> _Template:
    """The template of ``call``'s bound Definition; `bind` returns one object a binding, which ``seen`` keeps alive."""
    fn = bind(cast(CompositeDefinition, call.definition), **call.statics)
    if (t := seen.get(id(fn))) is None:
        ret = fn.signature()[1]
        names = [k for k, _ in ret.fields] if isinstance(ret, RecordType) else []
        try:
            lay: I.RowLayout | None = I.layout(fn)
        except ValueError:
            lay = None
        outs = {f"o{j}": f"o{j}" for j in range(len(lay.outs) if lay else 0)} | {k: f"o{j}" for j, k in enumerate(names)}
        t = seen[id(fn)] = _Template(fn, descriptor_id(fn), lay, outs)
    return t


class _Wiring:
    """Each call's input ports as Core's declarations in its rank's own units, and the count of each refused kind."""

    def __init__(self, units: Mapping[CallId, _Unit], regions: Mapping[str, Region]) -> None:
        self.units, self.regions = units, regions
        self.cuts: dict[str, dict[str, int]] = {}
        self.wires: dict[int, list[I.Wire]] = {}
        self.reads: dict[int, list[I.Read]] = {}
        self.read: dict[str, Region] = {}
        self.ingress: dict[int, list[tuple[str, str, int, int]]] = {}
        self.free: dict[int, list[tuple[str, str, int, tuple[str, tuple[int, ...]]]]] = {}
        self.joins: list[tuple[int, int, I.Wire]] = []
        self.row_words: dict[str, int] = {}
        self.writers: dict[CallId, set[CallId]] = {}
        self.refused: Counter[str] = Counter()
        self.first: dict[str, str] = {}
        self.bad: set[CallId] = set()
        self.port_reads = 0

    def refuse(self, kind: str, n: int, where: str) -> None:
        self.refused[kind] += n
        self.first.setdefault(kind, where)

    def call(self, at: CallId, sources: Mapping[str, tuple[Source, ...]]) -> None:
        u = self.units[at]
        lay = u.template.layout
        if lay is None:
            self.refuse("layout", 1, u.template.tid)
            self.bad.add(at)
            return
        ports = {p: _Port(p, words, width, outer) for (p, words), width, outer in zip(lay.rows, lay.widths, lay.outer)}
        if set(sources) != set(ports) or not all(sources.values()):
            self.refuse("unfilled", 1, f"{at} {u.template.tid} reads {sorted(sources)} of {sorted(ports)}")
            self.bad.add(at)
            return
        for p, pieces in sources.items():
            self.port_reads += 1
            if (kind := self._port(at, u, ports[p], pieces)) is not None:
                self.refuse(kind, 1, f"{at} {u.template.tid} {p}")
                self.bad.add(at)

    def _port(self, at: CallId, u: _Unit, port: _Port, pieces: tuple[Source, ...]) -> str | None:
        kinds = {type(s) for s in pieces}
        outputs = [s for s in pieces if isinstance(s, Output)]
        if any(s.call not in self.units for s in outputs):
            return "unfilled"
        if Carried in kinds or any(self.units[s.call].replay_block != u.replay_block for s in outputs):
            return "carried"
        if any(isinstance(s, Weights) and s.region in self.regions and self.regions[s.region].rank != u.rank
               for s in pieces):
            return "peer"
        if len(kinds) > 1:
            return "mixed"
        if kinds == {Output}:
            return self._wire(at, u, port, outputs)
        if kinds <= {Constant, Advised}:
            row = 16 * port.words // port.outer
            if sum(len(s.words) * s.bits if isinstance(s, Constant) else s.rows * row if isinstance(s, Advised) else 0
                   for s in pieces) != 16 * port.words:
                return "width"
            self.free.setdefault(u.rank, []).append((u.template.tid, port.name, u.local, ("advice", ())))
            return None
        if kinds == {Tokens}:
            self.ingress.setdefault(u.rank, []).append((u.template.tid, port.name, u.local, at.step))
            return None
        if kinds == {Weights}:
            if len(pieces) > 1:
                return "registered-rows"
            assert isinstance(pieces[0], Weights)
            return self._read(u, port, pieces[0])
        return "partial"

    def _wire(self, at: CallId, u: _Unit, port: _Port, pieces: Sequence[Output]) -> str | None:
        k, writers = len(pieces), [self.units[s.call] for s in pieces]
        outs = [w.template.out(s.port) for s, w in zip(pieces, writers)]
        sizes = {dict(w.template.layout.outs).get(o) if w.template.layout and o else None
                 for o, w in zip(outs, writers)}
        whole = None not in outs and all(s.columns is None and (s.rows is None or (s.rows.start, s.rows.stop) == (0, w.rows))
                    for s, w in zip(pieces, writers))
        if not whole or sizes != {port.words // k} or port.words % k or port.outer % k:
            return "partial"
        if self.cuts.setdefault(u.template.tid, {}).setdefault(port.name, k) != k:
            return "cut"
        for q, (s, w, o) in enumerate(zip(pieces, writers, outs)):
            assert o is not None
            cut = (q, 1) if k > 1 else (0, 1)
            wire = I.Wire(u.template.tid, port.name, w.template.tid, o, at=u.local, radix=(1,), base=w.local, step=(1,),
                          cut=cut)
            if w.rank == u.rank:
                self.wires.setdefault(u.rank, []).append(wire)
            else:
                self.joins.append((u.rank, w.rank, wire))
                self.free.setdefault(u.rank, []).append((u.template.tid, port.name, u.local,
                                                         ("peer", cut if k > 1 else ())))
            self.writers.setdefault(at, set()).add(s.call)
        return None

    def _read(self, u: _Unit, port: _Port, piece: Weights) -> str | None:
        """A region read whole, or its rows ``piece.rows`` of the port's words over their count each, from the leaf a
        multiple of the port's words, as Core's read takes them."""
        region = self.regions.get(piece.region)
        if region is None:
            raise Refused("parameter-unmapped", f"{piece.region} is no region of the registered weights")
        words = region.leaves * region.leaf_bits // 16
        if region.leaf_bits != port.width or (piece.rows is None and words != port.words):
            return "registered-width"
        base = 0
        if piece.rows is not None:
            n = piece.rows.stop - piece.rows.start
            if n < 1 or port.words % n or piece.rows.start % n or words % (port.words // n) or \
                    piece.rows.stop * (port.words // n) > words:
                return "registered-rows"
            if self.row_words.setdefault(region.name, port.words // n) != port.words // n:
                return "registered-width"
            base = piece.rows.start * (port.words // n)
        if self.cuts.setdefault(u.template.tid, {}).setdefault(port.name, 1) != 1:
            return "cut"
        self.read[region.name] = region
        self.reads.setdefault(u.rank, []).append(I.Read(u.template.tid, port.name, region.name, at=u.local, radix=(1,),
                                                        base=base, step=(1,)))
        return None


def _assemble(name: str, plans: Sequence[StepPlan], blocks: tuple[ReplayBlock, ...], units: Mapping[CallId, _Unit],
              counts: Counter[tuple[str, int]], w: _Wiring) -> Emitted:
    """The joined circuit: rank ``r``'s units of a template after rank ``r - 1``'s, its own wires after theirs, then
    the join's wires, each reading another rank's output; and each rank's own circuit, which `Ranks` names by digest, its
    declarations at its own units and names, the rows the join's wires fill named free of kind peer."""
    ranks = max((len(p.launches) for p in plans), default=0)
    fns = {u.template.tid: u.template.fn for u in units.values()}
    off = {(tid, r): sum(counts[tid, q] for q in range(r)) for tid in fns for r in range(ranks)}
    cuts = {tid: {p: k for p, k in ps.items() if k > 1} for tid, ps in w.cuts.items()}
    cuts = {tid: ps for tid, ps in cuts.items() if ps}
    order = _order(units, w.writers)
    external = {f"{t}/{p}" for g in w.ingress.values() for t, p, _, _ in g}
    external |= {f"{units[o.call].template.tid}/{units[o.call].template.out(o.port)}" for p in plans
                 for emits in p.emits.values() for o in emits}
    own, joined = [], []
    for r in range(ranks):
        own.append(_declared(w, order, r, lambda t: 0, lambda n, r=r: n.removeprefix(f"r{r}/"), True))
        joined.append(_declared(w, order, r, lambda t, r=r: off[t, r], lambda n: n, False))
    joins = tuple(x for r in range(ranks) for x in I.coalesce(
        [_pattern(x, at=x.at + off[x.reader, rr], base=x.base + off[x.writer, wr]) for rr, wr, x in w.joins if rr == r]))
    windows = []
    for r, d in enumerate(own):
        mine = {t: n for (t, q), n in counts.items() if q == r and n}
        rc = Circuit(f"{name}/r{r}", tuple((fns[t], n) for t, n in mine.items()),
                     cuts={t: c for t, c in cuts.items() if t in mine},
                     registered=_registered({n.removeprefix(f"r{r}/"): g for n, g in w.read.items() if g.rank == r}, d.reads),
                     wires=d.wires, ingress=d.ingress, order=d.order, free=d.free)
        windows.append(I.Rank(hashlib.sha512(canonical_json(I.circuit_of(rc.description()))).hexdigest(), rc.units,
                              len(rc.wires)))
    c = Circuit(name, tuple((fn, sum(counts[tid, r] for r in range(ranks))) for tid, fn in fns.items()),
                external=tuple(sorted(external)), cuts=cuts,
                registered=_registered(w.read, [x for d in joined for x in d.reads]),
                ranks=I.Ranks(tuple(windows)),
                order=tuple((t, off[t, q] + a, n) for t, q, a, n in order),
                wires=(*(x for d in joined for x in d.wires), *joins), ingress=tuple(x for d in joined for x in d.ingress),
                free=tuple(x for d in joined for x in d.free))
    index = {tid: k for k, tid in enumerate(c.ids)}
    instances = sorted((Instance(template=u.template.tid, unit=off[u.template.tid, u.rank] + u.local,
                                 replay_block=u.replay_block, step=at.step, rank=at.rank, launch=at.launch, call=at.call)
                        for at, u in units.items()), key=lambda i: (index[i.template], i.unit))
    return Emitted(circuit=c, replay_blocks=blocks, instances=tuple(instances))


@dataclass(frozen=True)
class _Declared:
    """One rank's declarations, its units shifted by ``at`` of their template and its registered names by ``named``."""

    wires: tuple[I.Wire, ...]
    reads: tuple[I.Read, ...]
    ingress: tuple[I.Ingress, ...]
    order: tuple[tuple[str, int, int], ...]
    free: tuple[I.Free, ...]


def _declared(w: _Wiring, order: Sequence[tuple[str, int, int, int]], r: int, at: Any, named: Any,
              peers: bool) -> _Declared:
    """Rank ``r``'s declarations; ``peers``: with the rows another rank's outputs fill, named free."""
    free = [(t, p, a, key) for t, p, a, key in w.free.get(r, []) if peers or key[0] != "peer"]
    return _Declared(
        wires=tuple(_pattern(x, at=x.at + at(x.reader), base=x.base + at(x.writer)) for x in I.coalesce(w.wires.get(r, []))),
        reads=tuple(_pattern(x, at=x.at + at(x.reader), param=named(x.param)) for x in I.coalesce(w.reads.get(r, []))),
        ingress=tuple(I.Ingress(t, p, a + at(t), n, s) for t, p, a, n, s in _runs(w.ingress.get(r, []))),
        order=tuple((t, a + at(t), n) for t, q, a, n in order if q == r),
        free=tuple(I.Free(t, p, a + at(t), n, kind, (cut[0], cut[1]) if cut else None)
                   for t, p, a, n, (kind, cut) in _runs(free)))


def _registered(read: Mapping[str, Region], reads: Sequence[I.Read]) -> I.Registered | None:
    """The regions ``read`` (by the name the circuit reads them by) as Core's registered parameters in 16-bit leaves,
    32-bit regions in 32-bit rows, and ``reads``. An 8-bit region's leaves are committed two to a 16-bit word, the
    lower leaf in the low bits, which is how a port's row packs them."""
    if not read:
        return None
    return I.Registered({n: g.leaves * g.leaf_bits // 16 for n, g in read.items()}, (), tuple(reads),
                        formats={n: {"row_schema": SCHEMA_HM96_SHA512_ROW_V2, "word_bits": 32}
                                 for n, g in read.items() if g.leaf_bits == 32})


def _pattern(p: Any, **edit: Any) -> Any:
    fields = {k: getattr(p, k) for k in ("reader", "port", *p.key_fields, "at", "radix", "base", "step", "cut")}
    return type(p)(**{**fields, **edit})


def _runs(items: Sequence[tuple[str, str, int, Any]]) -> list[tuple[str, str, int, int, Any]]:
    """``(template, port, unit, key)`` merged into runs ``(template, port, first unit, units, key)`` of consecutive
    units of one key (a step, or a free row's kind and cut)."""
    out: list[tuple[str, str, int, int, Any]] = []
    for t, p, a, s in sorted(items):
        if out and out[-1][:2] == (t, p) and out[-1][4] == s and out[-1][2] + out[-1][3] == a:
            out[-1] = (t, p, out[-1][2], out[-1][3] + 1, s)
        else:
            out.append((t, p, a, 1, s))
    return out


def _order(units: Mapping[CallId, _Unit], writers: Mapping[CallId, set[CallId]]) -> list[tuple[str, int, int, int]]:
    """Core's order of the units' ranges, ``(template, rank, first own unit, units)``: the calls in plan order, step by
    step and launch by launch, the ranks' in rank order (a collective reads every rank's earlier launch), a range cut where the template, the rank or the replay block changes or a call reads one in
    its own range. Each replay block's units are then one run of the root order."""
    out: list[list[Any]] = []
    current: set[CallId] = set()
    block = -1
    for at in sorted(units, key=lambda c: (c.step, c.launch, c.rank, c.call)):
        u = units[at]
        last = out[-1] if out else None
        if (last is not None and (last[0], last[1]) == (u.template.tid, u.rank) and last[2] + last[3] == u.local
                and u.replay_block == block and not writers.get(at, set()) & current):
            last[3] += 1
            current.add(at)
        else:
            out.append([u.template.tid, u.rank, u.local, 1])
            current = {at}
        block = u.replay_block
    return [(t, r, a, n) for t, r, a, n in out]
