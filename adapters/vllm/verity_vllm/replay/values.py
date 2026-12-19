"""A proof block's input and output values, read from the arguments its aligned launches name."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from functools import partial
from typing import Any

import numpy as np

from verity.circuits.defs import FunctionDefinition, bind

from ..compiler.circuit import applications
from ..compiler.description import Instance
from ..compiler.plan import CallId, Output, StepPlan, Weights
from ..errors import Refused, where
from ..kernels.kernel import Argument, Paged, Rows, ViewRule, Wired
from .align import Alignment, Reader, pages

Values = Mapping[str, np.ndarray]
"""A block's values by port: each an array of words, its Definition's leaves as unsigned integers."""


Moment = tuple[int, str, bool]
"""Argument ``argument`` of a rank's observed launch ``launch`` (the index of the planned launch it aligns with), as it
was when that launch began (False) or ended (True): a storage names memory, which a step reuses and rewrites."""


class Unwritten(Refused):
    """``values-unavailable``: rows of a port that the engine wrote nothing into (`Argument.live`)."""

    def __init__(self, detail: str) -> None:
        super().__init__("values-unavailable", detail)


def instance_values(instance: Instance, plan: StepPlan, alignment: Alignment, reader: Reader) -> tuple[Values, Values]:
    """``instance``'s inputs then outputs, in its Definition's port order; a registered value is no value of the block
    and is left out. An output is read at its launch's end, a wired input at its writer's end, any other input at its
    launch's start, each at the launch that holds it; of a per-row call, a row-wise port's row ``instance.row``.
    Refused ``values-unavailable`` for an instance ``alignment`` does not cover, or a port the engine keeps in no
    argument or wrote only in part."""
    cid = CallId(step=instance.step, rank=instance.rank, launch=instance.launch, call=instance.call)
    if (plan.step, alignment.step, alignment.rank) != (instance.step, instance.step, instance.rank) or \
            cid not in alignment.ports:
        raise Refused("values-unavailable", f"step {instance.step} rank {instance.rank} launch {instance.launch} call "
                                    f"{instance.call} is not in the alignment of step {alignment.step} rank "
                                    f"{alignment.rank}")
    call = plan.launches[cid.rank][cid.launch].launch.calls[cid.call]
    n = applications(call)

    def row(value: np.ndarray) -> np.ndarray:
        return value.reshape(n, -1)[instance.row] if n > 1 else value

    def rows(place: Argument, output: bool) -> slice:
        """A row-wise port's row ``instance.row``: an input of a row a token, an output of a row a token or of
        windows, a row each of the call's rows."""
        wise = place.rows is Rows.PER_TOKEN or (output and isinstance(place.rows, tuple))
        return slice(instance.row, instance.row + 1) if n > 1 and wise else slice(None)

    inputs: dict[str, np.ndarray] = {}
    for port, read in _reads(plan, cid).items():
        place = call.inputs[port]
        with where(f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} port {port}"):
            if isinstance(place, Wired) and place.rest:
                raise Refused("values-unavailable", "the rest of a wired port, which the engine left in its writer's "
                                                    "argument")
            inputs[port] = _whole(reader, cid.rank, read, place, call.rows, rows(place, False)) \
                if isinstance(place, Argument) else row(np.concatenate([_written(plan, p, reader) for p in read]))
    outputs = {}
    for port, place in call.outputs.items():
        with where(f"step {cid.step} rank {cid.rank} launch {cid.launch} call {cid.call} port {port}"):
            outputs[port] = _whole(reader, cid.rank, _at(place, cid.launch, True), place, call.rows,
                                   rows(place, True)).ravel()
    return {k: v.ravel() for k, v in inputs.items()}, outputs


def keep(plan: StepPlan, asked: Collection[CallId]) -> tuple[frozenset[Moment], ...]:
    """By rank, the moments `instance_values` reads for the ``asked`` calls of ``plan``, those `emitted` reads, and
    every paged view's slots, which alignment reads: what the second engine keeps of the step."""
    out: list[set[Moment]] = [set() for _ in plan.launches]
    for cid in asked:
        call = plan.launches[cid.rank][cid.launch].launch.calls[cid.call]
        for port, read in _reads(plan, cid).items():
            if isinstance(place := call.inputs[port], Argument):
                out[cid.rank].update(_moments(place, read))
            else:
                for rank, moments in map(partial(_moment, plan), read):
                    out[rank].update(moments)
        for place in call.outputs.values():
            out[cid.rank].update(_moments(place, _at(place, cid.launch, True)))
    for rank, moments in (_moment(plan, p) for pieces in plan.emits.values() for p in pieces):
        out[rank].update(moments)
    for rank, launches in enumerate(plan.launches):
        for k, planned in enumerate(launches):
            out[rank].update((k if a.launch is None else a.launch, a.view.slots, False) for call in planned.launch.calls
                             for a in (*call.inputs.values(), *call.outputs.values())
                             if isinstance(a, Argument) and isinstance(a.view, Paged))
    return tuple(frozenset(m) for m in out)


def emitted(plan: StepPlan, request: int, reader: Reader) -> tuple[int, ...]:
    """The tokens ``plan`` predicts at ``request``'s logits rows, as the replay computed them; the step emits
    a prefix of them, up to the first the engine wrote nothing for. Refused ``values-unavailable`` for a row that is
    not one token."""
    out = []
    for piece in plan.emits.get(request, ()):
        try:
            value = _written(plan, piece, reader)
        except Unwritten:
            break
        if value.size != 1:
            raise Refused("values-unavailable", f"step {plan.step}: request {request}'s token is {value.size} words")
        out.append(int(value[0]))
    return tuple(out)


def _reads(plan: StepPlan, cid: CallId) -> dict[str, Any]:
    """Each input port of call ``cid`` that is a value of its block: an argument's moment at the launch's start, or a
    wired port's pieces, each read at its writer's end. A registered port is no value of the block."""
    planned = plan.launches[cid.rank][cid.launch]
    call, sources = planned.launch.calls[cid.call], planned.sources[cid.call]
    out: dict[str, Any] = {}
    for port in _inputs(call.definition, call.statics):
        place, pieces = call.inputs[port], sources[port]
        if not all(isinstance(p, Weights) for p in pieces):
            out[port] = _at(place, cid.launch, False) if isinstance(place, Argument) else \
                tuple(p for p in pieces if isinstance(p, Output))
    return out


def _at(place: Argument, launch: int, end: bool) -> Moment:
    """The moment ``place`` is read at, of a call at ``launch``."""
    return (launch if place.launch is None else place.launch, place.argument, end)


def _moments(place: Argument, moment: Moment) -> set[Moment]:
    """``moment`` and its count of written rows, of a port the engine stores."""
    if place.view is ViewRule.UNSTORED:
        return set()
    return {moment} | ({(moment[0], place.live, moment[2])} if place.live is not None else set())


def _moment(plan: StepPlan, piece: Output) -> tuple[int, set[Moment]]:
    """The rank of ``piece``'s writer, and the moments it is read at."""
    c = piece.call
    place = plan.launches[c.rank][c.launch].launch.calls[c.call].outputs[piece.port]
    return c.rank, _moments(place, _at(place, c.launch, True))


def _written(plan: StepPlan, piece: Output, reader: Reader) -> np.ndarray:
    """What ``piece``'s writer wrote, its rows ``piece.rows`` and of each its columns ``piece.columns``."""
    c = piece.call
    writer = plan.launches[c.rank][c.launch].launch.calls[c.call]
    place = writer.outputs[piece.port]
    rows = slice(None) if piece.rows is None else slice(piece.rows.start, piece.rows.stop)
    value = _whole(reader, c.rank, _at(place, c.launch, True), place, writer.rows, rows)
    if (cut := piece.columns) is not None:
        value = value.reshape(len(value), -1)[:, [cut.offset + i * cut.stride + j for i in range(cut.count)
                                                  for j in range(cut.width)]]
    return value.ravel()


def _whole(reader: Reader, rank: int, moment: Moment, place: Argument, rows: range | None,
           chosen: slice = slice(None)) -> np.ndarray:
    """`_port`'s rows ``chosen``, each element its low ``place.bits`` bits. Refused `Unwritten` for a row the engine
    wrote nothing into, ``values-unavailable`` for a port it stores nowhere or an element past its bits."""
    if place.view is ViewRule.UNSTORED:
        raise Refused("values-unavailable", f"the engine keeps {place.argument} in no argument")
    value = _port(reader, rank, moment, place, rows)[chosen]
    if place.live is not None:
        written = _written_rows(reader, rank, moment, place)[chosen]
        if not written.all():
            raise Unwritten(f"rows {np.flatnonzero(~written).tolist()} of {place.argument} at launch {moment[0]}, past "
                            f"the counts in {place.live}")
    if place.bits is not None:
        low = value & np.array((1 << place.bits) - 1, dtype=value.dtype)
        if (low != value).any():
            raise Refused("values-unavailable", f"{place.argument} at launch {moment[0]} holds an element past its "
                                                f"low {place.bits} bits")
        value = low.astype(f"<u{place.bits // 8}")
    return value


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
    argument = reader.read(rank, *moment)
    if isinstance(place.view, Paged):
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
        return parts[0] if len(parts) == 1 else np.concatenate([q.ravel() for q in parts])
    if place.rows is Rows.PER_TOKEN and rows is not None:
        return argument[rows.start:rows.stop]
    return argument


def _inputs(definition: FunctionDefinition, statics: Mapping[str, object]) -> tuple[str, ...]:
    bound = bind(definition, **statics) if statics else definition  # type: ignore[arg-type]
    return tuple(name for name, _ in bound.signature()[0])  # type: ignore[attr-defined]
