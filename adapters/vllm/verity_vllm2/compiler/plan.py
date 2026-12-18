"""One step's advice to the ordered launches each rank's engine must make: the one prediction the circuit and the
replay both read."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..advice import Arrive, Step
from ..kernels.dispatch import Dispatch
from ..kernels.kernel import Launch
from ..model.describe import Model


@dataclass(frozen=True, kw_only=True)
class StepPlan:
    """Step ``step``'s launches, ``launches[rank]`` in the order that rank's engine makes them, in replay block
    ``replay_block``."""

    step: int
    replay_block: int
    launches: tuple[tuple[Launch, ...], ...]


def plan_step(dispatch: Dispatch, models: Sequence[Model], requests: Mapping[int, Arrive], step: Step,
              replay_block: int) -> StepPlan:
    """The plan of ``step``, ``models`` one a rank and ``requests`` every request open in it: its passes (padding to
    the launch size, prefill chunks, draft passes), each layer's operations and the launches of each one's kernel.
    Refused ``advice-malformed`` for a span of a request not open."""
    raise NotImplementedError
