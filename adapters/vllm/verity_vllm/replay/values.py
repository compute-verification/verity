"""A proof block's input and output values: read from the arguments its aligned launches name; an output the engine keeps
no copy of computed by its Definition; advice the epoch's canonical choice."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from itertools import accumulate

import numpy as np

from verity.circuits.defs import FunctionDefinition, bind
from verity.circuits.evaluation.reference import evaluate
from verity.circuits.types import Type

from ..compiler.circuit import Application, Canonical, Template, applications, template
from ..compiler.plan import Advised, CallId, Constant, Output, Planned, Source, StepPlan, Weights, output
from ..errors import Refused, where
from ..kernels.kernel import Argument, Call, Columns, Gather, Indexed, Paged, Rows, ViewRule, Wired, ZeroPad
from .align import ITEMSIZE, Alignment, Reader, pages

Values = Mapping[str, np.ndarray]
"""A block's values by port: each an array of words, its Definition's leaves as unsigned integers."""


Moment = tuple[int, str, bool]
"""Argument ``argument`` of a rank's observed launch ``launch`` (the index of the planned launch it aligns with), as it
was when that launch began (False) or ended (True): a storage names memory, which a step reuses and rewrites."""


class Unwritten(Refused):
    """``values-unavailable``: rows of a port that the engine wrote nothing into (`Argument.live`)."""

    def __init__(self, detail: str) -> None:
        super().__init__("values-unavailable", detail)


def application_values(application: Application, plan: StepPlan, alignment: Alignment, reader: Reader,
                       advice: Canonical) -> tuple[Values, Values]:
    """``application``'s inputs then outputs, in its Definition's port order; a registered value is no value of the
    block and is left out. An output is read at its launch's end, a wired input at its writer's end, any other input at
    its launch's start, each at the launch that holds it; of a per-row call, a row-wise port's row
    ``application.row``. An output the engine keeps no copy of (`ViewRule.UNSTORED`), or its rows past `Argument.live`'s
    counts, is the writer's Definition applied to the writer's inputs; advice is ``advice``'s canonical choice. Refused
    ``values-unavailable`` for an application ``alignment`` does not cover, or an input argument the engine stores
    nowhere or wrote only in part."""
    cid = application.call
    if (plan.step, alignment.step, alignment.rank) != (cid.step, cid.step, cid.rank) or cid not in alignment.ports:
        raise Refused("values-unavailable", f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} is "
                                            f"not in the alignment of step {alignment.step} rank {alignment.rank}")
    step = _Step(plan, reader, advice)
    return step.inputs(cid, application.row, registered=False), step.outputs(cid, application.row)


def _carried(planned: Planned) -> Iterator[tuple[Argument, tuple[Source, ...]]]:
    """Ports whose rows alignment compares by value, with the sources for those rows."""
    for call, sources in zip(planned.launch.calls, planned.sources, strict=True):
        for port, a in call.inputs.items():
            if isinstance(a, Argument) and a.carried:
                yield a, sources[port]


def carried_outputs(plans: Iterable[StepPlan]) -> dict[int, dict[Output, int]]:
    """Group cross-step carried rows by producer step, with their last consumer in replay order."""
    needed: dict[int, dict[Output, int]] = defaultdict(dict)
    for plan in plans:
        ports = (pieces for launches in plan.launches for planned in launches for _, pieces in _carried(planned))
        for pieces in ports:
            for piece in pieces:
                if isinstance(piece, Output) and piece.call.step < plan.step:
                    needed[piece.call.step][piece] = plan.step
    return needed


def keep(plan: StepPlan, asked: Collection[CallId], later: Collection[Output] = ()) -> tuple[frozenset[Moment], ...]:
    """By rank, the moments `application_values` reads for the ``asked`` calls of ``plan`` (a call it computes, every
    input of it), those `emitted` reads, and every paged view's slots, copy's indices and carried port, which alignment
    reads, including outputs needed by later steps (``later``)."""
    out: list[set[Moment]] = [set() for _ in plan.launches]
    for retained in later:
        rank, moments = _moment(plan, retained)
        out[rank].update(moments)
    todo, seen = list(asked), set()
    while todo:
        cid = todo.pop()
        if cid in seen:
            continue
        seen.add(cid)
        call = _call(plan, cid)
        for port in _ports(plan, cid, _recomputed(call)):
            place = call.inputs[port]
            if isinstance(place, Argument):
                out[cid.rank].update(_moments(place, _at(place, cid.launch, False)))
                continue
            for piece in _sources(plan, cid)[port]:
                if isinstance(piece, Output):
                    rank, moments = _moment(plan, piece)
                    out[rank].update(moments)
                    if _recomputed(_call(plan, piece.call)):
                        todo.append(piece.call)
        for place in call.outputs.values():
            out[cid.rank].update(_moments(place, _at(place, cid.launch, True)))
    for outputs in plan.rank_outputs:
        for rank, moments in (_moment(plan, p) for pieces in outputs.values() for p in pieces):
            out[rank].update(moments)
    for rank, launches in enumerate(plan.launches):
        for k, planned in enumerate(launches):
            out[rank].update((k if a.launch is None else a.launch, a.view.slots, False) for call in planned.launch.calls
                             for a in (*call.inputs.values(), *call.outputs.values())
                             if isinstance(a, Argument) and isinstance(a.view, Paged))
            for a, pieces in _carried(planned):
                out[rank].add(_at(a, k, False))
                for piece in pieces:
                    if isinstance(piece, Output) and piece.call.step == plan.step:
                        writer, moments = _moment(plan, piece)
                        out[writer].update(moments)
            out[rank].update((k, name, False) for c in planned.launch.copies
                             for name in ((c.table, c.starts) if isinstance(c, Gather) else
                                          (c.index,) if isinstance(c, Indexed) else ()))
    return tuple(frozenset(m) for m in out)


def emitted(plan: StepPlan, request: int, reader: Reader, rank: int = 0) -> tuple[int, ...]:
    """The tokens ``plan`` predicts at ``request``'s logits rows, as the replay computed them; the step emits
    a prefix of them, up to the first the engine wrote nothing for. Refused ``values-unavailable`` for a row that is
    not one token."""
    out = []
    for piece in plan.rank_outputs[rank].get(request, ()):
        c = piece.call
        writer = _call(plan, c)
        place = writer.outputs[piece.port]
        try:
            value = _whole(reader, c.rank, _at(place, c.launch, True), place, writer.rows, _slice(piece))
        except Unwritten:
            break
        value = _columns(value, piece.columns).ravel()
        if value.size != 1:
            raise Refused("values-unavailable", f"step {plan.step}: request {request}'s token is {value.size} words")
        out.append(int(value[0]))
    return tuple(out)


class _Step:
    """One replayed step's values on ``reader``: each port read, or computed where the engine keeps no copy."""

    def __init__(self, plan: StepPlan, reader: Reader, advice: Canonical) -> None:
        self.plan, self.reader, self.advice = plan, reader, advice
        self.templates: dict[int, Template] = {}
        self.applied: dict[tuple[CallId, int], dict[str, tuple[Sequence[int], int]]] = {}

    def inputs(self, cid: CallId, row: int, registered: bool) -> dict[str, np.ndarray]:
        """Application ``row`` of call ``cid``'s inputs; with ``registered``, its registered ports too, as the engine
        holds them."""
        call = _call(self.plan, cid)
        n = applications(call)
        out: dict[str, np.ndarray] = {}
        for port in _ports(self.plan, cid, registered):
            place = call.inputs[port]
            with where(f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} port {port}"):
                if isinstance(place, ZeroPad):
                    t = template(call, self.templates)
                    ty = t.types[t.params.index(port)]
                    width = ty.homogeneous_width()
                    if width is None:
                        raise Refused("values-unavailable", "zero padding needs leaves of one width")
                    out[port] = np.zeros(ty.leaves, dtype=_word(width))
                    continue
                if isinstance(place, Argument) and place.view is ViewRule.UNSTORED:
                    out[port] = _stated(_sources(self.plan, cid)[port])
                    continue
                if isinstance(place, Argument):
                    out[port] = _whole(self.reader, cid.rank, _at(place, cid.launch, False), place, call.rows,
                                       _row(place, n, row, False)).ravel()
                    continue
                value = np.concatenate([self.advised(cid, port, k) if isinstance(p, Advised) else self.produced(output(p))
                                        for k, p in enumerate(_sources(self.plan, cid)[port])])
                out[port] = value.reshape(n, -1)[row] if isinstance(place, Wired) and n > 1 else value
        return out

    def outputs(self, cid: CallId, row: int) -> dict[str, np.ndarray]:
        call = _call(self.plan, cid)
        n = applications(call)
        out = {}
        for port, place in call.outputs.items():
            with where(f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} port {port}"):
                out[port] = self.port(cid, port, _row(place, n, row, True)).ravel()
        return out

    def produced(self, piece: Output) -> np.ndarray:
        """What ``piece`` names of its writer's output: its rows ``piece.rows`` and of each its columns."""
        return _columns(self.port(piece.call, piece.port, _slice(piece)), piece.columns).ravel()

    def port(self, cid: CallId, port: str, rows: slice) -> np.ndarray:
        """Output ``port`` of call ``cid``, its rows ``rows`` as `_port` lays them out (a per-row call's, a row an
        application): read where the engine wrote it, computed where it keeps no copy."""
        call = _call(self.plan, cid)
        place = call.outputs[port]
        value, written = _stored(self.reader, cid.rank, _at(place, cid.launch, True), place, call.rows)
        if value is not None and written is None:
            return _low(value[rows], None, place)
        n = applications(call)
        if n == 1:
            leaves, width = self.apply(cid, 0)[port]
            if value is None:
                shape = (len(call.rows), -1) if place.rows is Rows.PER_TOKEN and call.rows is not None else (-1,)
                return _elements(leaves, width, None).reshape(shape)[rows]
            return _fill(value, written, leaves, width, place)[rows]
        if not (place.rows is Rows.PER_TOKEN or isinstance(place.rows, tuple)):
            raise Refused("values-unavailable", f"{place.argument}: a port no row of a per-row call holds alone, which "
                                                "the engine keeps no copy of")
        stored = None if value is None else value.reshape(n, -1)
        mask = None if written is None else written.reshape(n, -1)
        parts = []
        for r in range(n)[rows]:
            if stored is not None and (mask is None or mask[r].all()):
                parts.append(_low(stored[r], None, place))
                continue
            leaves, width = self.apply(cid, r)[port]
            parts.append(_elements(leaves, width, None) if stored is None else
                         _fill(stored[r], None if mask is None else mask[r], leaves, width, place))
        return np.stack(parts)

    def apply(self, cid: CallId, row: int) -> dict[str, tuple[Sequence[int], int]]:
        """Application ``row`` of call ``cid``: each output port's leaves and their width, its Definition applied to its
        inputs."""
        if (cid, row) not in self.applied:
            call = _call(self.plan, cid)
            t = template(call, self.templates)
            given = self.inputs(cid, row, registered=True)
            with where(f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} row {row} {t.tid}"):
                flat = evaluate(t.fn, *(_leaves(given[p], ty) for p, ty in zip(t.params, t.types, strict=True)))
                starts = list(accumulate(t.ret.leaf_widths(), initial=0))
                out: dict[str, tuple[Sequence[int], int]] = {}
                for port in call.outputs:
                    j, first, size, width = t.out(call, port) or (0, 0, 0, None)
                    if width is None:
                        raise Refused("values-unavailable", f"output {port} is no run of leaves of one width")
                    at = bisect_left(starts, starts[t.starts[j]] + first)
                    out[port] = (flat[at:at + size // width], width)
            self.applied[cid, row] = out
        return self.applied[cid, row]

    def advised(self, cid: CallId, port: str, piece: int) -> np.ndarray:
        """The canonical choice of advised piece ``piece`` of call ``cid``'s port ``port``, as the epoch's advice holds
        it."""
        runs = self.advice.get((cid, port, piece))
        if runs is None:
            raise Refused("values-unavailable", f"piece {piece} is advice with no canonical choice in the epoch's advice")
        return np.concatenate([np.full(c.count, c.leaf, _word(c.width)) for c in runs])


def _stated(pieces: Sequence[Source]) -> np.ndarray:
    """An input the engine keeps in no argument: its constants. Refused ``values-unavailable`` for any other piece."""
    if not all(isinstance(p, Constant) for p in pieces):
        raise Refused("values-unavailable", "an input kept in no argument whose sources are not the plan's constants")
    return np.concatenate([np.array(p.words, dtype=_word(p.bits)) for p in pieces if isinstance(p, Constant)])


def _call(plan: StepPlan, cid: CallId) -> Call:
    return plan.launches[cid.rank][cid.launch].launch.calls[cid.call]


def _recomputed(call: Call) -> bool:
    """Whether the engine may keep no copy of some of ``call``'s outputs, which the replay then computes."""
    return any(p.view is ViewRule.UNSTORED or p.live is not None for p in call.outputs.values())


def _sources(plan: StepPlan, cid: CallId) -> Mapping[str, tuple[Source, ...]]:
    return plan.launches[cid.rank][cid.launch].sources[cid.call]


def _ports(plan: StepPlan, cid: CallId, registered: bool) -> list[str]:
    """Call ``cid``'s input ports that are values of its block, in its Definition's order; with ``registered``, its
    registered ports too."""
    call, sources = _call(plan, cid), _sources(plan, cid)
    return [port for port in _inputs(call.definition, call.statics)
            if registered or not all(isinstance(p, Weights) for p in sources[port])]


def _row(place: Argument, n: int, row: int, output: bool) -> slice:
    """Of a per-row call of ``n`` applications, a row-wise port's row ``row``: an input of a row a token, an output of a
    row a token or of windows, a row each of the call's rows."""
    wise = place.rows is Rows.PER_TOKEN or (output and isinstance(place.rows, tuple))
    return slice(row, row + 1) if n > 1 and wise else slice(None)


def _slice(piece: Output) -> slice:
    return slice(None) if piece.rows is None else slice(piece.rows.start, piece.rows.stop)


def _columns(value: np.ndarray, cut: Columns | None) -> np.ndarray:
    """Of each row of ``value``, its columns ``cut``."""
    if cut is None:
        return value
    return value.reshape(len(value), -1)[:, [cut.offset + i * cut.stride + j for i in range(cut.count)
                                              for j in range(cut.width)]]


def _at(place: Argument, launch: int, end: bool) -> Moment:
    """The moment ``place`` is read at, of a call at ``launch``."""
    return (launch if place.launch is None else place.launch, place.argument, end)


def _moments(place: Argument, moment: Moment) -> set[Moment]:
    """``moment`` and its count of written rows, of a port the engine stores."""
    if place.view is ViewRule.UNSTORED:
        return set()
    joined = {(moment[0], name, moment[2]) for name in place.joined}
    return {moment} | joined | ({(moment[0], place.live, moment[2])} if place.live is not None else set())


def _moment(plan: StepPlan, piece: Output) -> tuple[int, set[Moment]]:
    """The rank of ``piece``'s writer, and the moments it is read at."""
    c = piece.call
    if c.step != plan.step:
        raise Refused("values-unavailable", f"writer {c} is outside step {plan.step}")
    place = _call(plan, c).outputs[piece.port]
    return c.rank, _moments(place, _at(place, c.launch, True))


def _whole(reader: Reader, rank: int, moment: Moment, place: Argument, rows: range | None,
           chosen: slice = slice(None)) -> np.ndarray:
    """`_port`'s rows ``chosen``, each element its low ``place.bits`` bits. Refused `Unwritten` for a row the engine
    wrote nothing into, ``values-unavailable`` for a port it stores nowhere or an element past its bits."""
    value, written = _stored(reader, rank, moment, place, rows)
    if value is None:
        raise Refused("values-unavailable", f"the engine keeps {place.argument} in no argument")
    if written is not None and not written[chosen].all():
        raise Unwritten(f"rows {np.flatnonzero(~written[chosen]).tolist()} of {place.argument} at launch {moment[0]}, "
                        f"past the counts in {place.live}")
    return _low(value[chosen], None, place)


def _stored(reader: Reader, rank: int, moment: Moment, place: Argument, rows: range | None
            ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """`_port`'s elements and, where the engine wrote only some (`Argument.live`), which; (None, None) for a port it
    keeps in no argument."""
    if place.view is ViewRule.UNSTORED:
        return None, None
    value = _port(reader, rank, moment, place, rows)
    if place.live is None:
        return value, None
    written = _written_rows(reader, rank, moment, place).reshape(value.shape)
    return value, None if written.all() else written


def _low(value: np.ndarray, written: np.ndarray | None, place: Argument) -> np.ndarray:
    """Each element its low ``place.bits`` bits. Refused ``values-unavailable`` for one the engine wrote past them."""
    if place.bits is None:
        return value
    low = value & np.array((1 << place.bits) - 1, dtype=value.dtype)
    if ((low != value) if written is None else (low != value) & written).any():
        raise Refused("values-unavailable", f"{place.argument} holds an element past its low {place.bits} bits")
    return low.astype(f"<u{place.bits // 8}")


def _fill(value: np.ndarray, written: np.ndarray | None, leaves: Sequence[int], width: int,
          place: Argument) -> np.ndarray:
    """``value`` where the engine wrote it, the computed ``leaves`` where it did not."""
    stored = _low(value, written, place)
    computed = _elements(leaves, width, stored).reshape(stored.shape)
    return computed if written is None else np.where(written, stored, computed)


def _word(width: int) -> np.dtype:
    """The unsigned integer that holds a leaf of ``width`` bits."""
    if not 0 < width <= 64:
        raise Refused("values-unavailable", f"a leaf of {width} bits")
    return np.dtype(f"<u{max(1, 1 << (width - 1).bit_length() >> 3)}")


def _leaves(value: np.ndarray, ty: Type) -> list[int]:
    """A port's value as its leaves: its elements, one a leaf, or their bits laid end to end, low first."""
    widths = ty.leaf_widths()
    if value.size == len(widths):
        return [int(x) for x in value.ravel()]
    word = value.dtype.itemsize * 8
    if value.size * word != sum(widths):
        raise Refused("values-unavailable", f"{value.size} elements of {word} bits for a port of {len(widths)} leaves "
                                            f"of {sum(widths)} bits")
    return _split(int.from_bytes(value.astype(value.dtype.newbyteorder("<")).tobytes(), "little"), widths)


def _elements(leaves: Sequence[int], width: int, like: np.ndarray | None) -> np.ndarray:
    """Computed leaves of ``width`` bits as a port's elements: ``like``'s, one a leaf or their bits laid end to end;
    else each leaf an element."""
    if like is None or like.size == len(leaves):
        dtype = _word(width) if like is None else like.dtype
        if like is not None and any(x >> (8 * dtype.itemsize) for x in leaves):
            raise Refused("values-unavailable", f"a computed leaf past the engine's {8 * dtype.itemsize}-bit elements")
        return np.asarray(leaves, dtype=dtype)
    word = like.dtype.itemsize * 8
    if like.size * word != len(leaves) * width:
        raise Refused("values-unavailable", f"{len(leaves)} computed leaves of {width} bits in {like.size} elements of "
                                            f"{word} bits")
    bits = sum(x << (i * width) for i, x in enumerate(leaves))
    return np.asarray(_split(bits, [word] * like.size), dtype=like.dtype)


def _split(bits: int, widths: Sequence[int]) -> list[int]:
    out, at = [], 0
    for w in widths:
        out.append(bits >> at & (1 << w) - 1)
        at += w
    return out


def _written_rows(reader: Reader, rank: int, moment: Moment, place: Argument) -> np.ndarray:
    """Whether the engine wrote each row of a port of windows, in `_port`'s order: a window's first ``n`` elements,
    ``n`` the element of ``place.live`` at the window's first index."""
    assert place.live is not None
    if not isinstance(place.rows, tuple):
        raise Refused("values-unavailable", f"{place.argument}: a port whose written rows are counted is one of windows")
    counts = reader.read(rank, moment[0], place.live, moment[2]).reshape(-1)
    return np.concatenate([np.arange(math.prod(n for n in w.size if n != 1)) < int(counts[w.start[0]])
                           for w in place.rows])


def _port(reader: Reader, rank: int, moment: Moment, place: Argument, rows: range | None) -> np.ndarray:
    """The elements of ``moment`` on rank ``rank`` that ``place`` names, as `align` places them: its windows
    concatenated by rows; a paged port's rows each a row."""
    value = _uncut(reader, rank, moment, place, rows)
    return value if place.cut is None else _columns(value, place.cut)


def _uncut(reader: Reader, rank: int, moment: Moment, place: Argument, rows: range | None) -> np.ndarray:
    argument = reader.read(rank, *moment)
    if place.rows_dim:
        argument = np.moveaxis(argument, place.rows_dim, 0)
    if isinstance(place.view, Paged):
        if place.view.dtype is not None:
            word = np.dtype(f"<u{ITEMSIZE[place.view.dtype]}")
            argument = np.ascontiguousarray(argument).view(word)
        slots = reader.read(rank, moment[0], place.view.slots, False)
        with where(f"rank {rank} launch {moment[0]} {place.argument}"):
            found = pages(place, rows, argument.shape, slots)
        return np.stack([argument[block].reshape(-1)[lo:hi] for block, lo, hi in found])
    if isinstance(place.rows, tuple):
        parts = []
        for w in place.rows:
            box = argument[tuple(slice(a, a + n) for a, n in zip(w.start, w.size, strict=True))].transpose(w.order)
            box = np.repeat(box, w.repeat, axis=0) if box.ndim and w.repeat > 1 else box
            parts.append(box.reshape([n for n in box.shape if n != 1]))
        return np.atleast_1d(parts[0]) if len(parts) == 1 else np.concatenate([q.ravel() for q in parts])
    if place.rows is Rows.PER_TOKEN and rows is not None:
        if place.joined:
            parts = [argument, *(reader.read(rank, moment[0], name, moment[2]) for name in place.joined)]
            return np.concatenate([p[rows.start:rows.stop].reshape(len(rows), -1) for p in parts], axis=1)
        return argument[rows.start:rows.stop]
    return argument


def _inputs(definition: FunctionDefinition, statics: Mapping[str, object]) -> tuple[str, ...]:
    bound = bind(definition, **statics) if statics else definition  # type: ignore[arg-type]
    return tuple(name for name, _ in bound.signature()[0])  # type: ignore[attr-defined]
