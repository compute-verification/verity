"""The plans of an epoch to Core's circuit: templates, wires, the registered regions, and the two levels of blocks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from verity.commitments.periods.interface import Circuit

from ..advice import Boundary
from ..model.weights import Region
from .plan import StepPlan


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


def circuit(name: str, plans: Sequence[StepPlan], boundaries: Sequence[Boundary], regions: Sequence[Region]) -> Emitted:
    """Core's circuit of ``plans``, its registered reads from ``regions`` and its replay blocks cut at ``boundaries``.
    Refused ``unstatable-wiring`` with the count of each form Core cannot state, before any coin."""
    raise NotImplementedError
