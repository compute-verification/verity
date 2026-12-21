"""The launches the second engine made, aligned against the plan: every call's ports located, or the first difference
refused.

What alignment establishes, rank by rank: each launch is the planned one (symbol, entry, constants, warps, grid); each
port lies in its argument as its view says; each input piece that is an output of this step and rank is read where its
writer wrote it, unchanged since (through copies and views); and an input of registered weights is written by no launch
of the step. Carried ports compare observed output rows even across steps in the same replay block.
It does not compare an input piece of another kind (tokens, constants, padding, carried rows, another rank's
outputs) with anything: those values reach a block from the replay's memory, and the emitted tokens are the check on
them."""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial
from typing import Literal, Protocol

import numpy as np

from ..compiler.plan import Advised, CallId, Constant, Output, Planned, Source, StepPlan, Tokens, Weights
from ..errors import Refused, where
from ..kernels.kernel import Argument, Columns, Copied, Entry, Gather, Indexed, Paged, Rows, ViewRule, Window, Wired
from .torch_ops import ALLOCATIONS, COPIES, FILLS, METADATA, VIEWS


@dataclass(frozen=True, kw_only=True)
class Storage:
    """A tensor argument as the engine passed it: ``offset`` and ``strides`` in elements of allocation ``allocation``."""

    allocation: int
    offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, kw_only=True)
class Observed:
    """One operation the engine ran on the rank that writes: a dispatcher op with no launch observed inside it (copies
    and fills among them), a Triton launch or a Python entry. ``arguments`` are its tensors by schema name, a result
    named ``return`` (one) or ``return.i``; ``constants`` its other arguments, a float as its ``repr``; ``outside``,
    made outside every pass of the step: the engine's bookkeeping between passes (its inputs, attention metadata, its
    request state), which no plan names."""

    symbol: str
    entry: Entry
    constants: Mapping[str, int | bool | str]
    warps: int | None
    grid: tuple[int, ...]
    arguments: Mapping[str, Storage]
    outside: bool = False


class Reader(Protocol):
    def read(self, rank: int, launch: int, argument: str, end: bool) -> np.ndarray:
        """Argument ``argument`` of rank ``rank``'s observed launch ``launch`` (the index of the planned launch it aligns
        with) as it was when that launch began (False) or ended (True), in its shape, words of its element's width."""
        ...


@dataclass(frozen=True, kw_only=True)
class Alignment:
    """Every call of one rank's plan of one step, with the storages each of its ports is read from or written to,
    concatenated; ``observed[k]`` is the index in what was observed of the launch planned at ``k``."""

    step: int
    rank: int
    ports: Mapping[CallId, Mapping[str, tuple[Storage, ...]]]
    observed: tuple[int, ...]


ITEMSIZE: Mapping[str, int] = {
    "bool": 1, "uint8": 1, "int8": 1, "float8_e4m3fn": 1, "float8_e5m2": 1, "int16": 2, "uint16": 2, "float16": 2,
    "bfloat16": 2, "int32": 4, "uint32": 4, "float32": 4, "int64": 8, "uint64": 8, "float64": 8,
}

Slots = Callable[[str], np.ndarray]
"""A launch's argument, by name, at its start: where a paged port's slots are read."""


@dataclass(frozen=True)
class _Write:
    """What the storage map knows of a region: written as output ``port`` of ``call``, copied from ``source``, or
    neither (``what`` names it)."""

    storage: Storage
    call: CallId | None
    port: str
    source: Storage | None
    what: str


class _Writes:
    """Append-only writer history for one step and rank.

    Only writes to the same allocation can overlap. Keep global ordinals so
    following a copy to another allocation still sees the source as of the copy.
    """

    def __init__(self) -> None:
        self._by_allocation: dict[int, list[tuple[int, _Write]]] = {}
        self.mark = 0
        # Attention heads repeatedly read the same rows at a launch boundary.
        # A prefix never changes. Scope the cache to this rank and step.
        self._latest: dict[tuple[Storage, int], tuple[int, _Write]] = {}

    def append(self, entry: _Write) -> None:
        self._by_allocation.setdefault(entry.storage.allocation, []).append((self.mark, entry))
        self.mark += 1

    def extend(self, entries: Iterable[_Write]) -> None:
        for entry in entries:
            self.append(entry)

    def latest(self, s: Storage, before: int) -> tuple[int, _Write] | None:
        """The last write touching any byte of s strictly before the given mark."""
        if (found := self._latest.get((s, before))) is not None:
            return found
        history = self._by_allocation.get(s.allocation)
        if not history:
            return None
        runs = _runs(s)
        for i, entry in reversed(history):
            if i < before and _overlaps(_runs(entry.storage), runs):
                self._latest[s, before] = i, entry
                return i, entry
        return None


DivergenceKind = Literal["missing", "extra", "signature", "argument", "layout", "weights", "carried-shape",
                         "carried-value", "prior-value"]


class Divergence(Refused):
    """A launch mismatch with a stable category separate from the private values in its detail."""

    def __init__(self, kind: DivergenceKind, detail: str) -> None:
        super().__init__("launch-diverged", detail)
        self.kind = kind

    def __reduce__(self):
        return Divergence, (self.kind, self.detail)


PriorRows = Mapping[Output, np.ndarray]


def align(plan: StepPlan, rank: int, seen: Sequence[Observed], reader: Reader,
          prior: PriorRows | None = None) -> Alignment:
    """Pair ``seen`` with rank ``rank``'s planned launches in order and hold each as the module docstring says, a paged
    port's slots read from ``reader``. Refused ``launch-diverged`` naming the step, rank and launch of the first
    difference, or a launch left over on either side; ``kernel-missing`` for a port in slots its launch does not locate."""
    steps = aligning(plan, rank, seen, reader, prior)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def aligning(plan: StepPlan, rank: int, seen: Sequence[Observed], reader: Reader,
             prior: PriorRows | None = None) -> Generator[int, None, Alignment]:
    """`align`, yielding each planned launch's index as it aligns: what aligned before a refusal is what was yielded."""
    planned = plan.launches[rank]
    log = _Writes()
    ports: dict[CallId, dict[str, tuple[Storage, ...]]] = {}
    observed: list[int] = []
    at: list[tuple[Observed, int]] = []
    for index, op in enumerate(seen):
        k = len(observed)
        with where(f"step {plan.step} rank {rank} launch {k}"):
            if not computes(op):
                log.extend(_aliases(op))
                continue
            if op.outside:
                log.extend(_bookkeeping(op))
                continue
            if k == len(planned):
                raise Divergence("extra", f"{op.symbol} is a launch the plan does not name")
            _signature(planned[k], op)
            at.append((op, log.mark))
            # Paged calls share immutable slot tables. Scope both caches to this
            # binding so the next launch need not keep its predecessor's tensors.
            launched = cache(partial(_launch, reader, rank, at))
            _bind(plan, rank, k, planned[k], launched, log, ports, reader, prior)
        observed.append(index)
        yield k
    if len(observed) < len(planned):
        k = len(observed)
        raise Divergence("missing", f"step {plan.step} rank {rank} launch {k}: "
                                         f"{planned[k].launch.signature.symbol} was planned and not made")
    return Alignment(step=plan.step, rank=rank, ports=ports, observed=tuple(observed))


def _slots(reader: Reader, rank: int, launch: int, argument: str) -> np.ndarray:
    return reader.read(rank, launch, argument, False)


Launched = Callable[[int], tuple[Observed, Slots, int]]
"""An aligned launch of the step by its planned index: what was observed, its slots, and the log's length as it
began."""


def _launch(reader: Reader, rank: int, at: Sequence[tuple[Observed, int]], k: int) -> tuple[Observed, Slots, int]:
    if not 0 <= k < len(at):
        raise Refused("launch-diverged", f"a port at launch {k}, which is not this launch or an earlier one")
    op, mark = at[k]
    return op, cache(partial(_slots, reader, rank, k)), mark


def computes(op: Observed) -> bool:
    """Whether ``op`` computes: anything but a view, an allocation, a fill, metadata or a copy that keeps the dtype."""
    if op.entry is not Entry.DISPATCHER:
        return True
    name = op.symbol.rsplit(".", 1)[0]
    if name in METADATA or name in VIEWS or name in ALLOCATIONS or name in FILLS:
        return False
    if name in COPIES:
        source, destination = (op.arguments.get(k) for k in COPIES[name])
        return source is None or destination is None or source.dtype != destination.dtype
    return True


def planned(op: Observed) -> bool:
    """Whether ``op`` is a launch the plan names: one that computes (`computes`), made inside a pass. Every other
    observed operation alignment reads only for what it leaves in storage. A launch's index among those of its step
    and rank is its planned index (a `values.Moment`'s)."""
    return computes(op) and not op.outside


def _bookkeeping(op: Observed) -> list[_Write]:
    """What ``op``, a launch outside every pass, may have written, each as written by no call: a dispatcher op's results,
    its ``out`` arguments and the ``self`` of an in-place op; every tensor argument of a Triton launch or a Python
    entry, whose writes the observer does not know."""
    what = f"{op.symbol}, outside the passes"
    if op.entry is not Entry.DISPATCHER:
        return [_Write(s, None, "", None, what) for s in op.arguments.values()]
    name = op.symbol.rsplit(".", 1)[0]
    return [_Write(s, None, "", None, what) for key, s in op.arguments.items()
            if key.split(".")[0] in ("return", "out") or (key == "self" and name.endswith("_"))]


def _aliases(op: Observed) -> list[_Write]:
    """What ``op``, which computes nothing (`computes`), leaves in storage: a view's fresh allocation as a copy, an
    allocation's or a fill's result as written by no call, a copy's destination as a copy."""
    name = op.symbol.rsplit(".", 1)[0]
    args = op.arguments
    if name in VIEWS:
        inputs = {s.allocation for k, s in args.items() if not k.startswith("return")}
        return [_Write(s, None, "", _need(args, "self", op), op.symbol) for key, s in args.items()
                if key.startswith("return") and s.allocation not in inputs]
    if name in ALLOCATIONS or name in FILLS:
        return [_Write(s, None, "", None, op.symbol) for key, s in args.items()
                if key.startswith("return") or (key == "self" and name.endswith("_"))]
    if name in COPIES:
        source, destination = (_need(args, k, op) for k in COPIES[name])
        if _canonical(source) != _canonical(destination):
            return [_Write(destination, None, "", source, op.symbol)]
    return []


def _need(args: Mapping[str, Storage], key: str, op: Observed) -> Storage:
    if key not in args:
        raise Divergence("argument", f"{op.symbol} has no tensor argument {key!r}")
    return args[key]


def _signature(planned: Planned, op: Observed) -> None:
    sig = planned.launch.signature
    constants = {k: v for k, v in op.constants.items() if k not in sig.strides}
    for field, want, got in (("symbol", sig.symbol, op.symbol), ("entry", sig.entry, op.entry),
                             ("constants", dict(sig.constants), constants), ("warps", sig.warps, op.warps),
                             ("grid", tuple(sig.grid), tuple(op.grid))):
        if want != got:
            raise Divergence("signature", f"{field} {got!r} where the plan names {want!r}")
    for name, (argument, dim) in sig.strides.items():
        s = _need(op.arguments, argument, op)
        if dim >= len(s.strides) or op.constants.get(name) != s.strides[dim]:
            raise Divergence("signature", f"constant {name} {op.constants.get(name)!r} where the plan names "
                                          f"{argument}'s stride {dim} ({s})")


def _bind(plan: StepPlan, rank: int, k: int, planned: Planned, launched: Launched, log: _Writes,
          ports: dict[CallId, dict[str, tuple[Storage, ...]]], reader: Reader, prior: PriorRows | None) -> None:
    """Locate every port of the launch's calls, hold each input to its sources as its launch began, then enter the
    launch's writes, but for an output an earlier launch holds, which is no write of this one. A wired port may read
    an earlier call of the same launch."""
    sig = planned.launch.signature
    op, slots, _ = launched(k)
    found: list[tuple[CallId, dict[str, tuple[Storage, ...]]]] = []
    for c, call in enumerate(planned.launch.calls):
        cid = CallId(step=plan.step, rank=rank, launch=k, call=c)
        sources = planned.sources[c]
        views: dict[str, tuple[Storage, ...]] = {}
        for port, place in call.inputs.items():
            with where(f"call {c} port {port}"):
                pieces = sources[port]
                if isinstance(place, Argument):
                    there, at_slots, mark = launched(k if place.launch is None else place.launch)
                    if place.carried:
                        _by_value(plan, rank, k if place.launch is None else place.launch, place, call.rows, pieces,
                                  reader, prior)
                    else:
                        _hold(_place(place, call.rows, there, at_slots, repeat=False), pieces, plan, rank, log, mark,
                              ports)
                    views[port] = _place(place, call.rows, there, at_slots, repeat=True)
                elif isinstance(place, Wired):
                    views[port] = _wired(pieces, plan, rank, {**ports, **dict(found)})
                else:
                    views[port] = ()
        for port, place in call.outputs.items():
            with where(f"call {c} port {port}"):
                there, at_slots, _ = launched(k if place.launch is None else place.launch)
                views[port] = _place(place, call.rows, there, at_slots, repeat=True)
        found.append((cid, views))
    paged = {p.argument for call in planned.launch.calls for p in call.outputs.values() if isinstance(p.view, Paged)}
    for name in (*sig.writes, *sig.scratch):
        if name not in paged:  # a cache is written at its rows' slots alone
            log.append(_Write(_need(op.arguments, name, op), None, "", None, f"{sig.symbol} {name}"))
    for copy in planned.launch.copies:
        log.extend(_gathered(copy, op, slots) if isinstance(copy, Gather) else _indexed(copy, op, slots)
                   if isinstance(copy, Indexed) else _copied(copy, op))
    for (cid, views), call in zip(found, planned.launch.calls, strict=True):
        for port, place in call.outputs.items():
            if place.launch in (None, k):
                log.extend(_Write(s, cid, port, None, "") for s in views[port])
        ports[cid] = views


def _by_value(plan: StepPlan, rank: int, k: int, place: Argument, rows: range | None, pieces: tuple[Source, ...],
              reader: Reader, prior: PriorRows | None = None) -> None:
    """Hold a carried port (`Argument.carried`) row by row: each output piece of this rank, as its writer's
    port held it as that launch ended, element for element, the wider's high bits zero; its prompt tokens and advised
    rows passed over. Check V2 placeholder tokens as zero even when shifted into the draft pass."""
    if place.rows is not Rows.PER_TOKEN or rows is None:
        raise Refused("launch-diverged", f"carried {place.argument} is not one row a token")
    got = reader.read(rank, k, place.argument, False)
    got = got.reshape(len(got), -1)[rows.start:rows.stop]
    at = 0
    for piece in pieces:
        if isinstance(piece, (Tokens, Advised)):
            at += piece.rows.stop - piece.rows.start if isinstance(piece, Tokens) else piece.rows
            continue
        if isinstance(piece, Constant) and piece.bits == 32 and piece.words and not any(piece.words):
            end = at + len(piece.words)
            if got[at:end].shape != (len(piece.words), 1) or np.any(_unsigned(got[at:end])):
                raise Divergence("carried-value", f"expected zero draft placeholders at rows {at}:{end} of {place.argument}")
            at = end
            continue
        if not isinstance(piece, Output) or piece.call.rank != rank or piece.columns is not None:
            raise Refused("launch-diverged", f"unsupported source {piece} of carried {place.argument}")
        c = piece.call
        if c.step == plan.step:
            value = writer_rows(plan, piece, reader)
        elif c.step < plan.step and prior is not None and piece in prior:
            value = prior[piece]
        else:
            raise Refused("values-unavailable", f"no earlier writer for carried {place.argument} from {piece}")
        mine = got[at:at + len(value)]
        if mine.shape != value.shape:
            raise Divergence("carried-shape", f"carried {place.argument} shape {mine.shape} where {piece.port} "
                                              f"of {c} has shape {value.shape}")
        if not np.array_equal(_unsigned(mine), _unsigned(value)):
            raise Divergence("carried-value" if c.step == plan.step else "prior-value",
                             f"rows {at}:{at + len(value)} of carried {place.argument} hold "
                             f"{mine.ravel().tolist()[:8]}, where {piece.port} of {c} is {value.ravel().tolist()[:8]}")
        at += len(value)


def writer_rows(plan: StepPlan, piece: Output, reader: Reader) -> np.ndarray:
    """Read the original writer's rows before advancing the engine. Preserve the full argument width."""
    c = piece.call
    rank = c.rank
    if c.step != plan.step or piece.columns is not None:
        raise Refused("launch-diverged", f"invalid carried output {piece} for step {plan.step}")
    writer = plan.launches[rank][c.launch].launch.calls[c.call]
    out = writer.outputs[piece.port]
    if writer.rows is None or not (out.rows is Rows.PER_TOKEN or isinstance(out.rows, tuple)):
        raise Refused("launch-diverged", f"carried output {piece.port} of {c}, not one row a token")
    value = reader.read(rank, c.launch if out.launch is None else out.launch, out.argument, True)
    if isinstance(out.rows, tuple):
        value = np.concatenate([value[tuple(slice(a, a + n) for a, n in zip(w.start, w.size, strict=True))]
                                .transpose(w.order).ravel() for w in out.rows]).reshape(len(writer.rows), -1)
    else:
        value = value.reshape(len(value), -1)[writer.rows.start:writer.rows.stop]
    if piece.rows is not None:
        value = value[piece.rows.start:piece.rows.stop]
    if not len(value) or (piece.rows is not None and len(value) != piece.rows.stop - piece.rows.start):
        raise Divergence("carried-shape", f"missing writer rows for {piece}")
    return value


def _unsigned(value: np.ndarray) -> np.ndarray:
    """Each element's bits as an unsigned integer."""
    return np.ascontiguousarray(value).view(f"u{value.dtype.itemsize}").astype(np.uint64)


def _gathered(g: Gather, op: Observed, slots: Slots) -> list[_Write]:
    """`Gather` ``g``'s rows, each a copy of its slot's bytes in the cache, seen as ``g.into``'s elements."""
    cache, into = _need(op.arguments, g.cache, op), _need(op.arguments, g.into, op)
    if len(cache.shape) < 2 or len(into.shape) != 2 or not _laid_out(cache, ViewRule.CONTIGUOUS) \
            or not _laid_out(into, ViewRule.ROW_MAJOR):
        raise Refused("launch-diverged", f"{g.cache} ({cache}) or {g.into} ({into}) is no cache of blocks or rows")
    size, item = _itemsize(cache.dtype), _itemsize(into.dtype)
    block, per, width = cache.strides[0] * size, cache.shape[1], into.shape[1] * item
    table = slots(g.table)
    table = table.reshape(table.shape[0], -1) if table.ndim else table.reshape(1, 1)
    starts = slots(g.starts).reshape(-1)
    out = []
    for b in range(len(starts) - 1):
        for p in range(int(starts[b + 1] - starts[b])):
            i, at = int(starts[b]) + p, g.start + p % per * g.stride
            if i >= into.shape[0] or b >= table.shape[0] or p // per >= table.shape[1] or at + width > block:
                raise Refused("launch-diverged", f"row {i} of {g.into}: position {p} of request {b} outside "
                                                 f"{g.into} ({into}), {g.table} of shape {table.shape} or a block")
            first = cache.offset * size + int(table[b, p // per]) * block + at
            if not 0 <= int(table[b, p // per]) < cache.shape[0] or first % item:
                raise Refused("launch-diverged", f"row {i} of {g.into}: block {table[b, p // per]} outside {g.cache} "
                                                 f"or its row not {item}-byte aligned")
            source = Storage(allocation=cache.allocation, offset=first // item, shape=(1, into.shape[1]),
                             strides=(into.shape[1], 1), dtype=into.dtype)
            row = replace(into, offset=into.offset + i * into.strides[0], shape=(1, into.shape[1]))
            out.append(_Write(row, None, "", source, f"{op.symbol} {g.into}"))
    return out


def _copied(c: Copied, op: Observed) -> list[_Write]:
    """`Copied` ``c``'s rows, each a copy of the source's row of its index."""
    source, into = _need(op.arguments, c.source, op), _need(op.arguments, c.into, op)
    if len(source.shape) != 2 or len(into.shape) != 2 or source.dtype != into.dtype or \
            min(source.shape[0], into.shape[0]) < c.rows or source.shape[1] < into.shape[1]:
        raise Refused("launch-diverged", f"{c.into} ({into}) holds no {c.rows} rows of {c.source} ({source})")
    return [_Write(replace(into, offset=into.offset + i * into.strides[0], shape=(1, into.shape[1])), None, "",
                   replace(source, offset=source.offset + i * source.strides[0], shape=(1, into.shape[1])),
                   f"{op.symbol} {c.into}") for i in range(c.rows)]


def _indexed(c: Indexed, op: Observed, slots: Slots) -> list[_Write]:
    """`Indexed` ``c``'s rows, each a copy of the source's row its index names."""
    source, into = _need(op.arguments, c.source, op), _need(op.arguments, c.into, op)
    index = slots(c.index).reshape(-1)
    if not source.shape or not into.shape or source.shape[1:] != into.shape[1:] or source.dtype != into.dtype \
            or len(index) != into.shape[0] or not all(0 <= int(r) < source.shape[0] for r in index):
        raise Refused("launch-diverged", f"{c.into} ({into}) is no rows of {c.source} ({source}) at {c.index} "
                                         f"{index.tolist()[:8]}")
    return [_Write(replace(into, offset=into.offset + i * into.strides[0], shape=(1, *into.shape[1:])), None, "",
                   replace(source, offset=source.offset + int(r) * source.strides[0], shape=(1, *source.shape[1:])),
                   f"{op.symbol} {c.into}") for i, r in enumerate(index)]


def _place(place: Argument, rows: range | None, op: Observed, slots: Slots, *, repeat: bool) -> tuple[Storage, ...]:
    """The storages of ``place`` in ``op``'s arguments, each held to ``place.view``; a window's rows repeated only
    with ``repeat``, as the port reads them, and once each as its sources name them without; a paged port's a storage
    a row, of one row."""
    if place.view is ViewRule.UNSTORED:
        return ()
    s = _need(op.arguments, place.argument, op)
    if place.rows_dim:
        if place.rows_dim >= len(s.shape):
            raise Refused("launch-diverged", f"{place.argument} ({s}) has no dimension {place.rows_dim}")
        s = replace(s, shape=_first(s.shape, place.rows_dim), strides=_first(s.strides, place.rows_dim))
    if place.live is not None:
        _need(op.arguments, place.live, op)
    if isinstance(place.view, Paged):
        out = []
        if place.view.dtype is not None:
            s = _retyped(s, place.view.dtype)
        for block, lo, hi in pages(place, rows, s.shape, slots(place.view.slots)):
            inside = replace(s, offset=s.offset + block * s.strides[0], shape=s.shape[1:], strides=s.strides[1:])
            if _laid_out(inside, ViewRule.CONTIGUOUS):
                inside = replace(inside, shape=(_numel(inside),), strides=(1,))
            row = _sub(inside, lo, hi)
            if row is None:
                raise Refused("launch-diverged", f"a row of {place.argument} is no strided view")
            out.append(replace(row, shape=(1, *row.shape), strides=(0, *row.strides)))
        return tuple(out)
    if place.view is ViewRule.UNLOCATED:
        raise Refused("kernel-missing", f"{place.argument} is a KV cache whose slots the launch does not locate")
    if place.joined:
        return _joined(place, rows, op)
    if isinstance(place.rows, tuple):
        chosen = [(_window(s, w), w.repeat) for w in place.rows]
    elif place.rows is Rows.PER_TOKEN and rows is not None:
        if not s.shape or rows.step != 1 or rows.stop > s.shape[0]:
            raise Divergence("layout", f"rows {rows} outside {place.argument} ({s})")
        chosen = [(replace(s, offset=s.offset + rows.start * s.strides[0], shape=(len(rows), *s.shape[1:])), 0)]
    else:
        chosen = [(s, 0)]
    for t, _ in chosen:
        if not _laid_out(t, place.view):
            raise Divergence("layout", f"{place.argument} is not {place.view.value} ({t})")
    if place.cut is not None:
        chosen = [(_columns(t, place.cut), k) for t, k in chosen]
    return tuple(_repeat(t, k if repeat else 1) if k else t for t, k in chosen)


def pages(place: Argument, rows: range | None, shape: Sequence[int], slots: np.ndarray) -> list[tuple[int, int, int]]:
    """A paged port's rows (`kernel.Paged`), each ``(block, first, end)``: its elements' range in its block's elements
    in index order, ``slots`` the content of the paged view's slot argument. Refused ``launch-diverged`` for a row
    outside the argument, a slot or table entry outside the cache, or rows of another form."""
    paged = place.view
    assert isinstance(paged, Paged)
    if len(shape) <= paged.dim or paged.dim < 1:
        raise Refused("launch-diverged", f"{place.argument} of shape {tuple(shape)} has no slot dimension "
                                         f"{paged.dim}")
    size, inner = shape[paged.dim], math.prod(shape[1:])
    found: list[tuple[int, int, int, int]] = []
    if isinstance(place.rows, tuple):
        table = slots.reshape(slots.shape[0], -1) if slots.ndim else slots.reshape(1, 1)
        if len(place.rows) != len(paged.tables):
            raise Refused("launch-diverged", f"{len(place.rows)} windows over {len(paged.tables)} table rows")
        for w, at in zip(place.rows, paged.tables, strict=True):
            last = w.start[0] + w.size[0] - 1
            if len(w.start) != 2 or w.order != (0, 1) or w.repeat != 1 or w.start[1] + w.size[1] > paged.width \
                    or not 0 <= at < table.shape[0] or (last if paged.direct else last // size) >= table.shape[1]:
                raise Refused("launch-diverged", f"window {w} of table row {at} outside {place.argument}'s "
                                                 f"rows of {paged.width} or its table of shape {table.shape}")
            if paged.direct and last + 1 < table.shape[1] and table[at, last + 1] != np.array(-1).astype(table.dtype):
                raise Refused("launch-diverged", f"table row {at} of {place.argument} holds slot {table[at, last + 1]} "
                                                 f"past the window's {w.size[0]} positions, where its padding is -1")
            for p in range(w.start[0], w.start[0] + w.size[0]):
                slot = int(table[at, p]) if paged.direct else int(table[at, p // size]) * size + p % size
                found.append((slot // size, slot % size, w.start[1], w.size[1]))
    elif place.rows is Rows.PER_TOKEN and rows is not None:
        flat = slots.ravel()
        if rows.stop > len(flat):
            raise Refused("launch-diverged", f"rows {rows} past the {len(flat)} slots of {paged.slots}")
        found += [(int(flat[t]) // size, int(flat[t]) % size, 0, paged.width) for t in rows]
    else:
        raise Refused("launch-diverged", "a paged port's rows are a slot mapping's or windows of a block "
                                         "table")
    out = []
    for block, place_in, column, width in found:
        lo = paged.start + place_in * paged.stride + column
        if not 0 <= block < shape[0] or lo + width > inner:
            raise Refused("launch-diverged", f"slot {block * size + place_in} outside {place.argument} of "
                                             f"shape {tuple(shape)}")
        out.append((block, lo, lo + width))
    return out


def _first(xs: tuple[int, ...], dim: int) -> tuple[int, ...]:
    return (xs[dim], *xs[:dim], *xs[dim + 1:])


def _retyped(s: Storage, dtype: str) -> Storage:
    """``s``'s bytes seen as elements of ``dtype``: its last dimension, contiguous, regrouped."""
    old, new = _itemsize(s.dtype), _itemsize(dtype)
    if not s.shape or s.strides[-1] != 1 or (s.shape[-1] * old) % new or (s.offset * old) % new or \
            any(t * old % new for t in s.strides[:-1]):
        raise Refused("launch-diverged", f"{s} seen as {dtype}")
    return Storage(allocation=s.allocation, offset=s.offset * old // new, shape=(*s.shape[:-1], s.shape[-1] * old // new),
                   strides=(*(t * old // new for t in s.strides[:-1]), 1), dtype=dtype)


def _joined(place: Argument, rows: range | None, op: Observed) -> tuple[Storage, ...]:
    """A joined port's storages (`Argument.joined`): each of its rows, one storage of one row an argument in order."""
    if place.rows is not Rows.PER_TOKEN or place.view is not ViewRule.ROW_MAJOR or rows is None or rows.step != 1:
        raise Refused("launch-diverged", f"{place.argument} joined to {place.joined} is not one row a token")
    parts = []
    for name in (place.argument, *place.joined):
        s = _need(op.arguments, name, op)
        if len(s.shape) != 2 or rows.stop > s.shape[0] or not _laid_out(s, ViewRule.ROW_MAJOR):
            raise Refused("launch-diverged", f"rows {rows} of {name} ({s}) are no rows of one row a token")
        parts.append(s)
    return tuple(replace(s, offset=s.offset + r * s.strides[0], shape=(1, s.shape[1])) for r in rows for s in parts)


def _laid_out(s: Storage, view: ViewRule) -> bool:
    if view is ViewRule.STRIDED:
        return True
    dims = list(zip(s.shape, s.strides, strict=True))
    if view is ViewRule.ROW_MAJOR:
        dims = dims[1:]
    inner = 1
    for size, stride in reversed(dims):
        if size != 1 and stride != inner:
            return False
        inner *= size
    return True


def _window(s: Storage, w: Window) -> Storage:
    """The box and order of ``w`` in ``s``, dimensions of extent 1 kept."""
    n = len(s.shape)
    if (len(w.start), len(w.size)) != (n, n) or sorted(w.order) != list(range(n)) or w.repeat < 1 or any(
            a < 0 or b < 0 or a + b > d for a, b, d in zip(w.start, w.size, s.shape, strict=True)):
        raise Refused("launch-diverged", f"window {w} outside {s}")
    offset = s.offset + sum(a * t for a, t in zip(w.start, s.strides, strict=True))
    return replace(s, offset=offset, shape=tuple(w.size[i] for i in w.order), strides=tuple(s.strides[i] for i in w.order))


def _repeat(s: Storage, k: int) -> Storage:
    """Each index of ``s``'s first dimension read ``k`` times, then the dimensions of extent 1 dropped; read once, the
    first stays, since a piece's rows are counted in it."""
    if not s.shape:
        return s
    dims = [(s.shape[0], s.strides[0]), (k, 0), *zip(s.shape[1:], s.strides[1:], strict=True)]
    kept = [(n, t) for i, (n, t) in enumerate(dims) if n != 1 or (i == 0 and k == 1)]
    return replace(s, shape=tuple(n for n, _ in kept), strides=tuple(t for _, t in kept))


def _local(piece: Source, plan: StepPlan, rank: int) -> bool:
    return isinstance(piece, Output) and (piece.call.step, piece.call.rank) == (plan.step, rank)


def _expected(pieces: tuple[Source, ...], ports: Mapping[CallId, Mapping[str, tuple[Storage, ...]]], plan: StepPlan
              ) -> list[tuple[Storage, Output]]:
    """What each local `Output` piece names: its writer's storages, row-sliced, in order."""
    out: list[tuple[Storage, Output]] = []
    for piece in pieces:
        assert isinstance(piece, Output)
        written = ports.get(piece.call, {}).get(piece.port)
        if written is None:
            raise Refused("launch-diverged", f"reads {piece.port} of {piece.call}, which no aligned call wrote")
        c = piece.call
        place = plan.launches[c.rank][c.launch].launch.calls[c.call].outputs[piece.port]
        if place.joined and piece.rows is not None:
            n = 1 + len(place.joined)
            chosen = list(written[piece.rows.start * n:piece.rows.stop * n])
            if piece.columns is not None:
                out.extend((s, piece) for s in _joined_columns(chosen, n, piece.columns))
                continue
        else:
            chosen = list(written) if piece.rows is None else _rows(written, piece.rows.start, piece.rows.stop)
        if piece.columns is not None and place.rows is Rows.WHOLE:
            # a call over the whole output holds it as one row, which the cut's runs span
            chosen = [replace(s, shape=(1, _numel(s)), strides=(_numel(s), 1)) if _laid_out(s, ViewRule.CONTIGUOUS)
                      else s for s in chosen]
        out.extend((_columns(s, piece.columns), piece) for s in chosen)
    return out


def _joined_columns(parts: list[Storage], n: int, cut: Columns) -> list[Storage]:
    """The columns ``cut`` of each row of a joined port, whose row is its ``n`` parts' one-row storages in order: each
    run of the cut, cut again where one part ends and the next begins."""
    out = []
    for r in range(0, len(parts), n):
        for k in range(cut.count):
            lo, base = cut.offset + k * cut.stride, 0
            hi = lo + cut.width
            for s in parts[r:r + n]:
                a, b = max(lo, base), min(hi, base + s.shape[-1])
                if a < b:
                    out.append(_columns(s, Columns(offset=a - base, width=b - a, stride=b - a, count=1)))
                base += s.shape[-1]
            if hi > base:
                raise Refused("launch-diverged", f"columns {lo}..{hi} of a joined row of {base}")
    return out


def _columns(s: Storage, cut: Columns | None) -> Storage:
    """The columns ``cut`` of each row of ``s``, whose rows' elements lie one after another."""
    if cut is None:
        return s
    if not s.shape or not _laid_out(s, ViewRule.ROW_MAJOR):
        raise Refused("launch-diverged", f"a column cut of {s}, whose rows are not laid out in order")
    shape, strides = (cut.count, cut.width), (cut.stride, 1)
    keep = [i for i, n in enumerate(shape) if n != 1 or i == 1]
    return replace(s, offset=s.offset + cut.offset, shape=(s.shape[0], *(shape[i] for i in keep)),
                   strides=(s.strides[0], *(strides[i] for i in keep)))


def _wired(pieces: tuple[Source, ...], plan: StepPlan, rank: int,
           ports: Mapping[CallId, Mapping[str, tuple[Storage, ...]]]) -> tuple[Storage, ...]:
    """A wired port's storages: its writers', in order, past which its rest is advice."""
    written = tuple(p for p in pieces if not isinstance(p, Advised))
    if not written or not all(_local(p, plan, rank) for p in written):
        raise Refused("launch-diverged", "a wired port reads no output of this step and rank")
    return tuple(s for s, _ in _expected(written, ports, plan))


def _hold(views: tuple[Storage, ...], pieces: tuple[Source, ...], plan: StepPlan, rank: int, log: _Writes,
          before: int, ports: Mapping[CallId, Mapping[str, tuple[Storage, ...]]]) -> None:
    """Hold an input's storages to its pieces: registered weights to no write of the step; where every piece is an
    output, each of this step and rank element by element at its place, in an argument that holds every piece (another
    rank's passed over at its rows) or only this rank's (a collective's own part); else each output piece of this step
    and rank among the storage read."""
    if all(isinstance(p, Weights) for p in pieces):
        for v in views:
            if log.latest(v, before) is not None:
                raise Divergence("weights", "reads registered weights a launch of this step wrote")
        return
    local = [p for p in pieces if _local(p, plan, rank)]
    if not local:
        return
    if all(isinstance(p, Output) for p in pieces):
        want: list[tuple[Storage, Output] | int] = []
        width = None
        for piece in pieces:
            assert isinstance(piece, Output)
            if _local(piece, plan, rank):
                mine = _expected((piece,), ports, plan)
                want.extend(mine)
                width = sum(_numel(x) for x, _ in mine) // _rows_of(plan, piece)
            else:
                want.append(_rows_of(plan, piece))
        assert width is not None
        if sum(map(_numel, views)) == sum(_numel(x[0]) for x in want if isinstance(x, tuple)):
            want = [x for x in want if isinstance(x, tuple)]
        for got, w, piece in _zip(views, [x if isinstance(x, tuple) else x * width for x in want]):
            _live(got, w, piece, log, before)
        return
    for w, piece in _expected(tuple(local), ports, plan):
        if not _contains(_union([_runs(v) for v in views if v.allocation == w.allocation]), _runs(w)):
            raise Refused("launch-diverged", f"{piece.port} of {piece.call} is not among the storage read")
        _live(w, w, piece, log, before)


def _rows_of(plan: StepPlan, piece: Output) -> int:
    """The rows ``piece`` names: its own, or its writer's call's."""
    if piece.rows is not None:
        return piece.rows.stop - piece.rows.start
    c = piece.call
    rows = plan.launches[c.rank][c.launch].launch.calls[c.call].rows
    if rows is None:
        raise Refused("launch-diverged", f"reads {piece.port} of {piece.call}, a value of no rows, beside "
                                         "others")
    return len(rows)


def _live(got: Storage, want: Storage, piece: Output, log: _Writes, before: int) -> None:
    """That ``got`` holds, unchanged since, what ``piece``'s writer wrote at ``want``; row by row where its rows were
    last written apart (a copy a row)."""
    held = got
    while True:
        found = log.latest(held, before)
        if found is None:
            raise Refused("launch-diverged", f"{held} holds nothing a planned call or a copy wrote this step")
        at, entry = found
        if not _contains(_runs(entry.storage), _runs(held)):
            if not held.shape or held.shape[0] < 2 or held.shape[:1] != want.shape[:1]:
                raise Refused("launch-diverged", f"{held} was partly overwritten by {entry.what or entry.call}")
            for r in range(held.shape[0]):
                mine = replace(held, offset=held.offset + r * held.strides[0], shape=(1, *held.shape[1:]))
                theirs = replace(want, offset=want.offset + r * want.strides[0], shape=(1, *want.shape[1:]))
                _live(mine, theirs, piece, log, before)
            return
        before = at
        if entry.source is None:
            break
        held = _copied_box(held, entry)
    if (entry.call, entry.port) != (piece.call, piece.port):
        wrote = entry.what or f"{entry.port} of {entry.call}"
        raise Refused("launch-diverged", f"reads what {wrote} wrote, where the plan names {piece.port} of "
                                         f"{piece.call}")
    if want.dtype not in (held.dtype, got.dtype) or _canonical(held) != _canonical(want):
        raise Refused("launch-diverged", f"reads {held}, where {piece.port} of {piece.call} is {want}")


def _copied_box(s: Storage, entry: _Write) -> Storage:
    """Where the copy ``entry`` read ``s``, all of its destination or a box of it (elements of the destination's size,
    its dimensions of more than one index each one of the destination's, at its stride, from some index): the same box
    of its source."""
    dest, source = entry.storage, entry.source
    assert source is not None
    if _canonical(s) == _canonical(dest):
        return source
    other = Refused("launch-diverged", f"reads part of a copy ({entry.what}) other than a box of it")
    dims = [d for d in range(len(dest.shape)) if dest.shape[d] > 1]
    if source.shape != dest.shape or _itemsize(s.dtype) != _itemsize(dest.dtype) or \
            len({dest.strides[d] for d in dims}) != len(dims) or any(dest.strides[d] <= 0 for d in dims):
        raise other
    at, left = [0] * len(dest.shape), s.offset - dest.offset
    for d in sorted(dims, key=lambda d: -dest.strides[d]):
        at[d], left = divmod(left, dest.strides[d])
    of = {dest.strides[d]: d for d in dims}
    mapped = [of.get(t) for t in s.strides]
    used = [d for n, d in zip(s.shape, mapped, strict=True) if n > 1]
    if left or len(set(used)) != len(used) or \
            not all(d is not None and 0 <= at[d] <= at[d] + n <= dest.shape[d]
                    for n, d in zip(s.shape, mapped, strict=True) if n > 1) or \
            not all(0 <= i < max(m, 1) for i, m in zip(at, dest.shape, strict=True)):
        raise other
    return replace(source, offset=source.offset + sum(i * t for i, t in zip(at, source.strides, strict=True)),
                   shape=s.shape, strides=tuple(0 if d is None else source.strides[d] for d in mapped))


def _numel(s: Storage) -> int:
    return math.prod(s.shape)


def _rows(storages: Sequence[Storage], start: int, stop: int) -> list[Storage]:
    """Rows ``start`` to ``stop`` of ``storages`` concatenated, a row being an index of the first dimension."""
    out, at = [], 0
    for s in storages:
        n = s.shape[0] if s.shape else 1
        lo, hi = max(start - at, 0), min(stop - at, n)
        if lo < hi:
            out.append(s if (lo, hi) == (0, n) else
                       replace(s, offset=s.offset + lo * s.strides[0], shape=(hi - lo, *s.shape[1:])))
        at += n
    if at < stop:
        raise Refused("launch-diverged", f"rows {start}:{stop} of a value of {at} rows")
    return out


def _sub(s: Storage, lo: int, hi: int) -> Storage | None:
    """Elements ``lo`` to ``hi`` of ``s`` in row-major order, where one strided view holds them."""
    if (lo, hi) == (0, _numel(s)):
        return s
    if not s.shape:
        return None
    inner = _numel(s) // s.shape[0] if s.shape[0] else 0
    if inner and lo % inner == 0 and hi % inner == 0:
        return replace(s, offset=s.offset + lo // inner * s.strides[0], shape=(hi // inner - lo // inner, *s.shape[1:]))
    row = lo // inner if inner else 0
    if inner and hi <= (row + 1) * inner:
        inside = replace(s, offset=s.offset + row * s.strides[0], shape=s.shape[1:], strides=s.strides[1:])
        return _sub(inside, lo - row * inner, hi - row * inner)
    return None


def _zip(got: Sequence[Storage], want: Sequence[tuple[Storage, Output] | int]) -> list[tuple[Storage, Storage, Output]]:
    """``got`` and ``want`` cut at each other's boundaries into pairs of equal element counts; a count in ``want``
    passes over that many elements of ``got``."""
    sizes = [w if isinstance(w, int) else _numel(w[0]) for w in want]
    if sum(map(_numel, got)) != sum(sizes):
        raise Refused("launch-diverged", f"reads {sum(map(_numel, got))} elements where its sources hold "
                                         f"{sum(sizes)}")
    out: list[tuple[Storage, Storage, Output]] = []
    i = j = a = b = 0
    while i < len(got) and j < len(want):
        g, w = got[i], want[j]
        n = min(_numel(g) - a, sizes[j] - b)
        if not isinstance(w, int) and n:
            x, y = _sub(g, a, a + n), _sub(w[0], b, b + n)
            if x is None or y is None:
                raise Refused("launch-diverged", f"a source's elements are no strided view of "
                                                 f"{g if x is None else w[0]}")
            out.append((x, y, w[1]))
        a, b = a + n, b + n
        if a == _numel(g):
            i, a = i + 1, 0
        if b == sizes[j]:
            j, b = j + 1, 0
    return out


def _itemsize(dtype: str) -> int:
    if dtype not in ITEMSIZE:
        raise Refused("launch-diverged", f"a tensor of dtype {dtype}, which alignment does not know")
    return ITEMSIZE[dtype]


@cache
def _canonical(s: Storage) -> tuple[int, int, tuple[tuple[int, int], ...]]:
    """``s``'s bytes as (allocation, first byte, (extent, byte stride) per dimension), dimensions merged where they
    can be: two storages with one canonical form hold the same bytes in the same order."""
    size = _itemsize(s.dtype)
    if _numel(s) == 0:
        return s.allocation, 0, ((0, 0),)
    dims = [(n, t * size) for n, t in zip(s.shape, s.strides, strict=True) if n != 1] + [(size, 1)]
    merged = [dims[-1]]
    for n, t in reversed(dims[:-1]):
        m, u = merged[0]
        if t == m * u:
            merged[0] = (n * m, u)
        else:
            merged.insert(0, (n, t))
    return s.allocation, s.offset * size, tuple(merged)


@cache
def _runs(s: Storage) -> np.ndarray:
    """The byte ranges ``s`` covers, sorted and merged, as rows (start, end); a canonical form's last dimension has
    byte stride 1."""
    _, first, dims = _canonical(s)
    if dims == ((0, 0),):
        return np.zeros((0, 2), dtype=np.int64)
    (length, _), outer = dims[-1], dims[:-1]
    starts = np.array([first], dtype=np.int64)
    for n, t in outer:
        starts = np.unique((starts[:, None] + np.arange(n, dtype=np.int64)[None, :] * t).ravel())
    return _merge(np.stack([starts, starts + length], axis=1))


def _merge(runs: np.ndarray) -> np.ndarray:
    if len(runs) == 0:
        return runs
    runs = runs[np.argsort(runs[:, 0], kind="stable")]
    reach = np.maximum.accumulate(runs[:, 1])
    begins = np.concatenate([[True], runs[1:, 0] > reach[:-1]])
    ends = np.concatenate([begins[1:], [True]])
    return np.stack([runs[begins, 0], reach[ends]], axis=1)


def _union(many: Sequence[np.ndarray]) -> np.ndarray:
    return _merge(np.concatenate(many)) if many else np.zeros((0, 2), dtype=np.int64)


def _overlaps(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) == 0 or len(b) == 0:
        return False
    # Rows are sorted, merged half-open intervals. Disjoint rows of the same
    # allocation dominate the backwards search for a writer.
    if a[-1, 1] <= b[0, 0] or b[-1, 1] <= a[0, 0]:
        return False
    if len(a) == len(b) == 1:
        return True
    i = np.searchsorted(a[:, 1], b[:, 0], side="right")
    inside = i < len(a)
    return bool(np.any(a[np.minimum(i, len(a) - 1), 0][inside] < b[inside, 1]))


def _contains(outer: np.ndarray, inner: np.ndarray) -> bool:
    if len(inner) == 0:
        return True
    if len(outer) == 1:
        return bool(outer[0, 0] <= inner[0, 0] and inner[-1, 1] <= outer[0, 1])
    i = np.searchsorted(outer[:, 0], inner[:, 0], side="right") - 1
    return bool(np.all(i >= 0) and np.all(outer[np.maximum(i, 0), 1] >= inner[:, 1]))
