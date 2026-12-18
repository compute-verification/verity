"""A proof block's input and output values, read from the arguments its aligned launches name."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from verity.circuits.defs import FunctionDefinition, bind

from ..compiler.circuit import Instance
from ..compiler.plan import CallId, Output, StepPlan, Weights
from ..errors import Refused
from ..kernels.kernel import Arg, Rows
from .align import Alignment

Values = Mapping[str, np.ndarray]
"""A block's values by port: each an array of words, its Definition's leaves as unsigned integers."""


Moment = tuple[int, str, bool]
"""Argument ``argument`` of a rank's observed launch ``launch`` (the index of the planned launch it aligns with), as it
was when that launch began (False) or ended (True): a storage names memory, which a step reuses and rewrites."""


class Reader(Protocol):
    def read(self, launch: int, argument: str, end: bool) -> np.ndarray:
        """The words of the moment ``(launch, argument, end)`` of one rank's last step, of its element's width."""
        ...


def instance_values(instance: Instance, plan: StepPlan, alignment: Alignment, reader: Reader) -> tuple[Values, Values]:
    """``instance``'s inputs then outputs, in its Definition's port order; a registered value is no value of the block
    and is left out. An output is read at its launch's end, a wired input at its writer's end, any other input at its
    launch's start. Refused ``unsupplied`` for an instance ``alignment`` does not cover."""
    cid = CallId(step=instance.step, rank=instance.rank, launch=instance.launch, call=instance.call)
    if (plan.step, alignment.step, alignment.rank) != (instance.step, instance.step, instance.rank) or \
            cid not in alignment.ports:
        raise Refused("unsupplied", f"step {instance.step} rank {instance.rank} launch {instance.launch} call "
                                    f"{instance.call} is not in the alignment of step {alignment.step} rank "
                                    f"{alignment.rank}")
    planned = plan.launches[cid.rank][cid.launch]
    call, sources = planned.launch.calls[cid.call], planned.sources[cid.call]
    inputs: dict[str, np.ndarray] = {}
    for port in _inputs(call.definition, call.statics):
        place, pieces = call.inputs[port], sources[port]
        if all(isinstance(p, Weights) for p in pieces):
            continue
        if isinstance(place, Arg):
            inputs[port] = _port(reader.read(cid.launch, place.argument, False), place, call.rows)
        else:
            inputs[port] = np.concatenate([_written(plan, p, reader) for p in pieces if isinstance(p, Output)])
    outputs = {port: _port(reader.read(cid.launch, place.argument, True), place, call.rows).ravel()
               for port, place in call.outputs.items()}
    return {k: v.ravel() for k, v in inputs.items()}, outputs


def _written(plan: StepPlan, piece: Output, reader: Reader) -> np.ndarray:
    """What ``piece``'s writer wrote, its rows ``piece.rows``."""
    c = piece.call
    writer = plan.launches[c.rank][c.launch].launch.calls[c.call]
    value = _port(reader.read(c.launch, writer.outputs[piece.port].argument, True), writer.outputs[piece.port],
                  writer.rows)
    return (value if piece.rows is None else value[piece.rows.start:piece.rows.stop]).ravel()


def _port(argument: np.ndarray, place: Arg, rows: range | None) -> np.ndarray:
    """The elements of ``argument`` that ``place`` names, as `align` places them: its windows concatenated by rows."""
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
