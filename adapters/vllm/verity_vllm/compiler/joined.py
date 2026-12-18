"""An epoch's description (`program.predict.epoch_circuit`) as one circuit joined from its ranks
(`verity.commitments.periods.interface.Circuit`), its two levels of blocks, and the map between the two.

`call_map` reads the description alone. Its root calls are the description's units on every rank, a step at a time in step
order: within a step each rank's calls keep the order its wires state them in, and of the ranks whose next call reads
nothing not yet placed, the least rank's goes next, so a call that reads a peer's part of a collective follows that part.
The calls of a step depend on no later step's, so a root call keeps its place as the epoch grows. Each root call is a
`Call`: its rank, its engine step, its template and its unit there (the adapter's stage-two block), its Definition, and
each operand's sources (`Source`) as the step's wires state them in full (`wiring.expand`'s ``whole``).

`translate` gives the circuit: each Definition one template, its units rank by rank (rank r's after rank r - 1's, the
ranks `Ranks` states), each step's root calls in ranges of the `Circuit.order` (a range one rank's consecutive units of
one template, cut where a call reads one before it in the range and at each step's end), each operand read whole from
its writers' output fields a `Wire` (a collective's port cut a row a part) and each registered operand a `Read` of its
rank's registered value; and the partition, coarse blocks the root calls of a stage-one block and fine blocks one call
each, checked with `partition_object.verify`. A rank's own wires and reads are coalesced apart from the others', so each
stays in its rank.

Refused before any coin (the adapter's `Refused`, its ``why`` each `Reason` with its step, kind and how many calls it
covers): a template no Definition states (``gap``), a step the description states no wires for (``unwired``), a step outside a closed stage-one
block (``block``), a template the catalog does not resolve (``uncatalogued``), a step whose wires state another count of
a template's calls than its units (``count``), a template whose ports are not whole rows of words (``layout``), two
templates of one Definition (``template``), and an operand whose sources the circuit has no declaration for (``source``:
a value carried from an earlier step, an input, a part of a result, several sources that are not each a whole output
field, a strided read, a call no template counts, a registered value of no stated size or other leaves).
"""
from __future__ import annotations

import ast
import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

from verity.circuits import partition_object as PO
from verity.circuits.codec import canonical_json, descriptor_id
from verity.circuits.defs import REGISTRY, CompositeDefinition, bind
from verity.commitments.periods import interface as I

from verity_vllm.base.errors import Refused

from .wiring import expand

__all__ = ["WEIGHTS", "Call", "CallMap", "Joined", "Reason", "Refused", "Source", "call_map", "translate"]

_ID = re.compile(r"([A-Za-z][A-Za-z0-9]*_v[0-9]+)(?:\{(.*)\})?", re.S)
#: a rank's registered value the wires' ``w`` sources read: the weights as the fold lays them out, ``r<rank>/`` before it
WEIGHTS = "weights"


@dataclass(frozen=True)
class Source:
    """A run of an operand's leaves: ``result``, leaves ``[base, base + count)`` of root call ``root``'s results (its output
    fields' leaves in order); ``registered``, of the value ``name`` (rank-qualified); ``carried``, what an earlier step
    left or the epoch carried in; ``input``, an input of class ``name``; ``unmapped``, a call of the step no template
    counts. ``rank`` is the rank whose value it is, a peer's for its part of a collective; ``shape`` a strided read's."""

    kind: str
    rank: int
    root: int | None = None
    name: str = ""
    base: int = 0
    count: int = 0
    shape: tuple = ()


@dataclass(frozen=True)
class Call:
    """A root call: on rank ``rank`` at engine step ``step``, unit ``unit`` of the description's template ``template``,
    a call of the Definition of descriptor id ``definition`` (the circuit's template); each output field's leaves, and
    each operand's sources in its parameter order."""

    rank: int
    step: int
    template: int
    unit: int
    definition: str
    results: tuple[int, ...]
    operands: tuple[tuple[Source, ...], ...]


@dataclass(frozen=True)
class Reason:
    """What the translation refuses: at engine step ``step`` (None: the description's), its ``kind``, ``what`` (the
    template, port or reason) and the root calls it covers."""

    step: int | None
    kind: str
    what: str
    calls: int

    def __str__(self) -> str:
        return f"step {self.step}: {self.kind}: {self.what} ({self.calls} calls)"


def _refused(why: Sequence[Reason]) -> Refused:
    """The adapter's `Refused` for a description `translate` refuses, every `Reason` its ``why``."""
    e = Refused([str(r) for r in why])
    e.why = tuple(why)  # type: ignore[attr-defined]
    return e


@dataclass(frozen=True)
class CallMap:
    """The root calls (`Call`, by root call), the root call of each (rank, template, unit), each stage-one block's root
    calls ``(boundary, lo, hi)``, and what is refused."""

    calls: tuple[Call, ...]
    roots: Mapping[tuple[int, int, int], int]
    blocks: tuple[tuple[int, int, int], ...]
    refused: tuple[Reason, ...]


@dataclass(frozen=True)
class Joined:
    """`translate`'s value: the circuit, its Program and template query (`Circuit.program`), the partition object of
    its two levels, and the map."""

    circuit: I.Circuit
    program: Any
    query: Mapping[str, Any]
    partition: Mapping[str, Any]
    map: CallMap


def _definition(did: str) -> Any:
    """The catalog's Definition named ``did``, a descriptor id or a Definition's own id (`SpecializedDefinition.id`, as the
    description names a template); ValueError for none."""
    from op_circuits.registry.catalog import load

    load()
    try:
        return I.resolve(did)
    except ValueError:
        fn = _bound(did)
    I.catalog(fn)
    return fn


def _bound(did: str) -> Any:
    m = _ID.fullmatch(did)
    base = REGISTRY.resolve(m[1]) if m else None
    if base is None:
        raise ValueError(f"{did}: names no Definition of the registry")
    if m[2] is None:
        return bind(base) if isinstance(base, CompositeDefinition) else base
    statics = {}
    for part in _top(m[2]):
        k, _, v = part.partition("=")
        statics[k] = _static(v)
    fn = bind(base, **statics)
    if fn.id != did:
        raise ValueError(f"{did}: binds to {fn.id}")
    return fn


def _top(text: str) -> list[str]:
    """``text`` cut at its commas outside brackets."""
    out, depth, at = [], 0, 0
    for i, ch in enumerate(text):
        depth += (ch in "([{") - (ch in ")]}")
        if ch == "," and not depth:
            out.append(text[at:i])
            at = i + 1
    return [*out, text[at:]] if text else out


def _static(v: str) -> Any:
    if v.startswith("(") and v.endswith(")"):
        return tuple(_static(x) for x in _top(v[1:-1]))
    if _ID.fullmatch(v):
        return _bound(v)
    if v.startswith("{"):
        raise ValueError(f"a static {v} named by its digest alone")
    return ast.literal_eval(v)


def _fields(fn: Any) -> tuple[Any, ...]:
    ret = fn.signature()[1]
    return tuple(f[1] if isinstance(f, tuple) else f for f in (getattr(ret, "fields", None) or (ret,)))


def _source(s: list, rank: int, at: int, place: Mapping[tuple[int, int], int | None]) -> tuple[Source, tuple[int, int] | None]:
    """The source ``s`` of the call at ``at`` on ``rank`` (a peer's ``["peer", q, s]`` at ``q``) and the call it reads."""
    if s[0] == "peer":
        return _source(s[2], int(s[1]), at, place)
    head = s[0]
    if head == "n":
        _, back, base, count, shape = s
        writer = (rank, at - int(back))
        if not 0 < int(back) <= at or place.get(writer) is None:
            return Source("unmapped", rank, base=int(base), count=int(count)), None
        return Source("result", rank, None, "", int(base), int(count), tuple(shape)), writer
    if head == "w":
        _, base, count, shape = s
        return Source("registered", rank, None, f"r{rank}/{WEIGHTS}", int(base), int(count), tuple(shape)), None
    if head == "h":
        return Source("carried", rank), None
    if head == "p":
        return Source("input", rank, None, str(s[1]), 0, int(s[2]), tuple(s[3])), None
    return Source("unstated", rank, None, str(head)), None


def call_map(records: Iterable[Mapping[str, Any]]) -> CallMap:
    """The description ``records``' root calls and their map (the module's docstring); refusals are listed, not raised."""
    ranks, templates, segments, wirings, steps, closed = 1, {}, {}, {}, [], set()
    for r in records:
        kind = r["kind"]
        if kind == "header":
            ranks = int(r["ranks"])
        elif kind == "template":
            templates[r["template"]] = r
        elif kind == "segment":
            segments[r["segment"]] = r["units"]
        elif kind == "wiring":
            wirings[r["wiring"]] = r["items"]
        elif kind == "step":
            steps.append(r)
        elif kind == "boundary":
            closed.add(int(r["boundary"]) - 1)
    refused: Counter[tuple[int | None, str, str]] = Counter()
    defs: dict[str, Any] = {}

    def definition(t: int, rank: int) -> str | None:
        rec = templates[t]
        if "gap" in rec:
            return None
        tid = rec["id"] if "id" in rec else rec["ids"][rank]
        if tid not in defs:
            try:
                fn = _definition(tid)
                defs[tid] = (descriptor_id(fn), tuple(f.leaves for f in _fields(fn)))
            except (TypeError, ValueError, SyntaxError):
                defs[tid] = None
        return tid if defs[tid] is not None else None

    calls: list[Call] = []
    roots: dict[tuple[int, int, int], int] = {}
    blocks: dict[int, list[int]] = {}
    for st in steps:
        s, units = int(st["step"]), [(int(t), int(n), int(at)) for t, n, at in st["units"]]
        everyone = ranks * sum(n for _, n, _ in units)
        if not everyone:
            continue
        if "wires" not in st:
            refused[(s, "unwired", str(st.get("unwired")))] += everyone
            continue
        if int(st["block"]) not in closed or int(st["block"]) < 0:
            refused[(s, "block", f"stage-one block {st['block']} is not closed by a boundary")] += everyone
            continue
        bad = False
        for t, n, _ in units:
            rec = templates[t]
            if "gap" in rec:
                refused[(s, "gap", f"template {t}: {rec['route']} ({rec['gap']})")] += ranks * n
                bad = True
            elif any(definition(t, q) is None for q in range(ranks)):
                refused[(s, "uncatalogued", f"template {t}: {rec.get('id') or rec['ids']}")] += ranks * n
                bad = True
        if bad:
            continue
        local: dict[int, list[tuple[str, list, tuple[int, int] | None]]] = {}
        for q in range(ranks):
            by_id = {definition(t, q): (t, at) for t, _, at in units}
            seen: Counter[int] = Counter()
            mine = []
            for did, _site, operands, _ in expand(wirings[st["wires"]["wiring"]], segments, st["wires"]["params"], q, whole=True):
                if did in by_id:
                    t, at = by_id[did]
                    mine.append((did, operands, (t, at + seen[t])))
                    seen[t] += 1
                else:
                    mine.append((did, operands, None))
            local[q] = mine
            for t, n, _ in units:
                if seen[t] != n:
                    refused[(s, "count", f"template {t}: the wires state {seen[t]} calls at rank {q}, the step {n}")] += ranks * n
                    bad = True
        if bad:
            continue
        place: dict[tuple[int, int], int | None] = {(q, i): (-1 if c[2] is not None else None)
                                                    for q, mine in local.items() for i, c in enumerate(mine)}
        read: dict[tuple[int, int], list[tuple[list[Source], list[tuple[int, int] | None]]]] = {}
        for (q, i), p in place.items():
            if p is None:
                continue
            read[(q, i)] = []
            for op in local[q][i][1]:
                got = [_source(x, q, i, place) for x in op]
                read[(q, i)].append(([g[0] for g in got], [g[1] for g in got]))
        nxt = dict.fromkeys(range(ranks), 0)
        first = len(calls)
        while any(nxt[q] < len(local[q]) for q in nxt):
            for q in sorted(nxt):
                i = nxt[q]
                if i >= len(local[q]):
                    continue
                if place[(q, i)] is None:
                    break
                if all(w is None or place[w] != -1 for _, ws in read[(q, i)] for w in ws):
                    break
            else:
                refused[(s, "order", "no rank's next call reads only placed calls")] += everyone
                bad = True
                break
            if place[(q, i)] is not None:
                did, _, (t, unit) = local[q][i]
                place[(q, i)] = len(calls)
                ops = tuple(tuple(replace(src, root=place[w]) if w is not None else src for src, w in zip(srcs, ws))
                            for srcs, ws in read[(q, i)])
                roots[(q, t, unit)] = len(calls)
                calls.append(Call(q, s, t, unit, *defs[did], ops))
            nxt[q] = i + 1
        if bad:
            del calls[first:]
            for k in [k for k, v in roots.items() if v >= first]:
                del roots[k]
            continue
        b = blocks.setdefault(int(st["block"]), [first, first])
        b[1] = len(calls)
    why = tuple(Reason(s, k, w, n) for (s, k, w), n in refused.items())
    return CallMap(tuple(calls), MappingProxyType(roots), tuple((k, lo, hi) for k, (lo, hi) in sorted(blocks.items()) if hi > lo),
                   why)


def _operand(c: Call, j: int, name: str, ty: Any, calls: Sequence[Call], registered: Mapping[str, tuple[int, int]],
             width: int) -> tuple[str, Any]:
    """Operand ``j`` (port ``name`` of type ``ty``) of ``c`` as ``("wires", [(writer root, field, part)], parts)``,
    ``("read", (name, base in 16-bit leaves))`` or ``("refused", why)``."""
    srcs = c.operands[j]
    kinds = {s.kind for s in srcs}
    if not srcs:
        return "refused", "no source"
    if any(s.shape for s in srcs):
        return "refused", "strided"
    if kinds == {"registered"} and len(srcs) == 1:
        s = srcs[0]
        if s.name not in registered:
            return "refused", f"registered: {s.name} has no stated size"
        leaves, bits = registered[s.name]
        if s.count != ty.leaves or bits != width or (s.base * bits) % 16 or s.base + s.count > leaves:
            return "refused", f"registered: {s.count} leaves of {bits} bits from {s.base}, not the port's {ty.leaves} of {width}"
        return "read", (s.name, s.base * bits // 16)
    if kinds != {"result"}:
        return "refused", next(k for k in ("carried", "input", "unmapped", "unstated", "registered") if k in kinds)
    parts = []
    for s in srcs:
        w = calls[s.root]
        starts = [sum(w.results[:k]) for k in range(len(w.results))]
        if s.base not in starts or w.results[starts.index(s.base)] != s.count:
            return "refused", "partial: a part of an output field"
        parts.append((s.root, starts.index(s.base)))
    if sum(s.count for s in srcs) != ty.leaves or len({s.count for s in srcs}) != 1:
        return "refused", "gathered: parts that do not tile the port in equal rows"
    return "wires", parts


def _rank_circuit(name: str, rank: int, templates: Sequence[tuple[Any, str]], units: Mapping[str, Sequence[int]],
                  off: Mapping[str, Sequence[int]], wires: Sequence[I.Wire], reads: Sequence[I.Read],
                  cuts: Mapping[str, Mapping[str, int]], order: Sequence[tuple[str, int, int, int]],
                  registered: Mapping[str, int]) -> I.Circuit:
    """Rank ``rank``'s own circuit: its units of each template, its own wires and reads at its own positions and names."""
    prefix = f"r{rank}/"
    mine = [(fn, units[tid][rank]) for fn, tid in templates if units[tid][rank]]
    ids = {tid for fn, tid in templates if units[tid][rank]}
    return I.Circuit(
        f"{name}/r{rank}", mine,
        wires=tuple(_pattern(w, at=w.at - off[w.reader][rank], base=w.base - off[w.writer][rank]) for w in wires),
        cuts={t: c for t, c in cuts.items() if t in ids},
        registered=I.Registered({k.removeprefix(prefix): v for k, v in registered.items() if k.startswith(prefix)}, (),
                                tuple(_pattern(r, at=r.at - off[r.reader][rank], param=r.param.removeprefix(prefix))
                                      for r in reads)) if any(k.startswith(prefix) for k in registered) else None,
        order=tuple((tid, at, n) for tid, q, at, n in order if q == rank))


def _pattern(p: Any, **edit: Any) -> Any:
    """The wire or read ``p`` with the fields ``edit`` names changed."""
    fields = {k: getattr(p, k) for k in ("reader", "port", *p.key_fields, "at", "radix", "base", "step", "cut")}
    return type(p)(**{**fields, **edit})


def _by_step(item: tuple[tuple[int | None, str, str], int]) -> tuple:
    (s, k, w), _ = item
    return (s is None, s or 0, k, w)


def translate(records: Iterable[Mapping[str, Any]], registered: Mapping[str, tuple[int, int]] | None = None,
              name: str = "epoch") -> Joined:
    """The description ``records`` as one circuit joined from its ranks, its partition and its map (the module's
    docstring). ``registered``: by rank-qualified name, each registered value's leaves as the wires number them and the
    bits of each. Raises `Refused`, naming every refusal, before building anything a refusal would leave incomplete."""
    registered = dict(registered or {})
    m = call_map(records)
    calls = m.calls
    refused: Counter[tuple[int | None, str, str]] = Counter({(r.step, r.kind, r.what): r.calls for r in m.refused})
    defs: dict[str, Any] = {}
    rows: dict[str, tuple[Any, tuple[int, ...]] | str] = {}
    for c in calls:
        if c.definition not in defs:
            fn = defs[c.definition] = _definition(c.definition)
            try:
                rows[c.definition] = (fn.signature()[0], I.layout(fn).widths)
            except ValueError as e:
                rows[c.definition] = str(e)
    ranks = 1 + max((c.rank for c in calls), default=0)
    units: dict[str, list[int]] = {}
    for c in calls:
        units.setdefault(c.definition, [0] * ranks)[c.rank] += 1
    cuts: dict[str, dict[str, int]] = {}
    links: list[tuple[Call, int, str, list[tuple[int, int]], int]] = []
    loads: list[tuple[Call, str, str, int]] = []
    for c in calls:
        if isinstance(rows[c.definition], str):
            refused[(c.step, "layout", rows[c.definition])] += 1
            continue
        params, widths = rows[c.definition]
        if len(params) != len(c.operands):
            refused[(c.step, "source", f"{c.definition}: {len(c.operands)} operands, {len(params)} parameters")] += 1
            continue
        for j, (port, ty) in enumerate(params):
            how, got = _operand(c, j, port, ty, calls, registered, widths[j])
            if how == "refused":
                refused[(c.step, "source", f"{c.definition} {port}: {got}")] += 1
                continue
            k = len(got) if how == "wires" else 1
            if cuts.setdefault(c.definition, {}).setdefault(port, k) != k:
                refused[(c.step, "source", f"{c.definition} {port}: read as {k} rows here and "
                                           f"{cuts[c.definition][port]} elsewhere")] += 1
                continue
            if how == "wires":
                links.append((c, j, port, got, k))
            else:
                loads.append((c, port, *got))
    shared = {tid: {c.template for c in calls if c.definition == tid} for tid in units}
    for tid, ts in shared.items():
        if len(ts) > 1:
            refused[(None, "template", f"{tid} is the Definition of templates {sorted(ts)}")] += sum(units[tid])
    if refused:
        raise _refused(tuple(Reason(s, k, w, n) for (s, k, w), n in sorted(refused.items(), key=_by_step)))
    off = {tid: [sum(u[:r]) for r in range(ranks)] for tid, u in units.items()}

    def pos(c: Call) -> int:
        return off[c.definition][c.rank] + c.unit

    own: list[list[I.Wire]] = [[] for _ in range(ranks)]
    join: list[list[I.Wire]] = [[] for _ in range(ranks)]
    for c, _j, port, parts, k in links:
        for q, (root, field) in enumerate(parts):
            w = calls[root]
            wire = I.Wire(c.definition, port, w.definition, f"o{field}", at=pos(c), radix=(1,), base=pos(w), step=(1,),
                          cut=(q, 1) if k > 1 else (0, 1))
            (own if w.rank == c.rank else join)[c.rank].append(wire)
    reads: list[list[I.Read]] = [[] for _ in range(ranks)]
    for c, port, value, base in loads:
        reads[c.rank].append(I.Read(c.definition, port, value, at=pos(c), radix=(1,), base=base, step=(1,)))
    own = [I.coalesce(ws) for ws in own]
    join = [I.coalesce(ws) for ws in join]
    reads = [I.coalesce(rs) for rs in reads]
    order: list[tuple[str, int, int, int]] = []
    current: set[int] = set()
    for root, c in enumerate(calls):
        last = order[-1] if order else None
        writers = {s.root for srcs in c.operands for s in srcs if s.root is not None}
        if (last is not None and last[:2] == (c.definition, c.rank) and last[2] + last[3] == c.unit
                and calls[root - 1].step == c.step and not writers & current):
            order[-1] = (*last[:3], last[3] + 1)
            current.add(root)
        else:
            order.append((c.definition, c.rank, c.unit, 1))
            current = {root}
    cuts = {t: {p: k for p, k in ps.items() if k > 1} for t, ps in cuts.items()}
    cuts = {t: ps for t, ps in cuts.items() if ps}
    templates = [(defs[tid], tid) for tid in units]
    params = {k: leaves * bits // 16 for k, (leaves, bits) in registered.items()}
    rank_of = []
    for r in range(ranks):
        rc = _rank_circuit(name, r, templates, units, off, own[r], reads[r], cuts, order, params)
        window = hashlib.sha512(canonical_json(I.circuit_of(rc.description()))).hexdigest()
        rank_of.append(I.Rank(window, {tid: u[r] for tid, u in units.items() if u[r]}, len(own[r])))
    circuit = I.Circuit(
        name, [(defs[tid], sum(u)) for tid, u in units.items()],
        wires=tuple(w for ws in (*own, *join) for w in ws), cuts=cuts,
        registered=I.Registered(params, (), tuple(r for rs in reads for r in rs)) if params else None,
        order=tuple((tid, off[tid][q] + at, n) for tid, q, at, n in order),
        ranks=I.Ranks(tuple(rank_of)))
    program, query = circuit.program()
    partition = PO.build(program, query, [[(lo, hi) for _, lo, hi in m.blocks], [(i, i + 1) for i in range(len(calls))]])
    verdict = PO.verify(partition, program)
    if not verdict.ok:
        raise ValueError(f"the partition of {name} is refused: {verdict}")
    return Joined(circuit, program, MappingProxyType(dict(query)), MappingProxyType(dict(partition)), m)
