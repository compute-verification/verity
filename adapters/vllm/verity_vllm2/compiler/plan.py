"""One step's advice to the ordered launches each rank's engine must make: the one prediction the circuit and the
replay both read."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..advice import Arrive, Step
from ..kernels.dispatch import Dispatch
from ..kernels.kernel import Launch, Operation
from ..model.describe import Model


@dataclass(frozen=True, kw_only=True)
class CallId:
    """Call ``call`` of launch ``launch`` of rank ``rank``'s plan of step ``step``: a call's identity in its epoch."""

    step: int
    rank: int
    launch: int
    call: int


@dataclass(frozen=True, kw_only=True)
class Slice:
    """Rows ``start`` to ``stop`` of a value, a row being one token's or one position's; ``stop`` is exclusive."""

    start: int
    stop: int


@dataclass(frozen=True, kw_only=True)
class Columns:
    """Within each row, ``count`` runs of ``width`` elements, ``stride`` apart, from element ``offset``."""

    offset: int
    width: int
    stride: int
    count: int


@dataclass(frozen=True, kw_only=True)
class Output:
    """Output port ``port`` of call ``call``, whole or its ``rows`` and ``columns``; the call may be another rank's or
    an earlier step's of the same replay block."""

    call: CallId
    port: str
    rows: Slice | None
    columns: Columns | None


@dataclass(frozen=True, kw_only=True)
class Weights:
    """The registered weights' region named ``region`` (`model.weights.Region.name`), whole."""

    region: str


@dataclass(frozen=True, kw_only=True)
class Tokens:
    """Prompt positions ``rows`` of request ``request``: a certified input."""

    request: int
    rows: Slice


@dataclass(frozen=True, kw_only=True)
class Carried:
    """Positions ``rows`` of request ``request``'s cache ``cache`` at layer ``layer`` on rank ``rank``, as the KV state
    copied out at the replay block's boundary holds them."""

    cache: str
    rank: int
    layer: int
    request: int
    rows: Slice


@dataclass(frozen=True, kw_only=True)
class Constant:
    """A value the advice fixes (positions, slot indices, padding): ``words`` of ``bits`` bits each."""

    words: tuple[int, ...]
    bits: int


@dataclass(frozen=True, kw_only=True)
class Advised:
    """A value the hardware decides and serving leaves as it chose (`kernels.kernel.AsAdvice`): ``bits`` bits of advice."""

    bits: int


Source = Output | Weights | Tokens | Carried | Constant | Advised
"""Where one piece of an input port's value comes from."""


@dataclass(frozen=True, kw_only=True)
class Planned:
    """One launch of the plan: the kernel's ``launch``, made for ``operation`` at ``layer`` (None outside the layers),
    and ``sources[i]`` where each input port of its call ``i`` comes from, the pieces concatenated by rows in order."""

    launch: Launch
    operation: Operation
    layer: int | None
    sources: tuple[Mapping[str, tuple[Source, ...]], ...]


@dataclass(frozen=True, kw_only=True)
class StepPlan:
    """Step ``step``'s launches, ``launches[rank]`` in the order that rank's engine makes them, in replay block
    ``replay_block``; ``emits[request]`` are the target's tokens at that request's logits rows, of which the step emits
    the first ``accepted`` + 1."""

    step: int
    replay_block: int
    launches: tuple[tuple[Planned, ...], ...]
    emits: Mapping[int, tuple[Output, ...]]


def plan_step(dispatch: Dispatch, models: Sequence[Model], requests: Mapping[int, Arrive], step: Step,
              replay_block: int) -> StepPlan:
    """The plan of ``step``, ``models`` one a rank and ``requests`` every request open in it: its passes (padding to
    the launch size, prefill chunks, draft passes), each layer's operations and the launches of each one's kernel.
    Refused ``advice-malformed`` for a span of a request not open."""
    raise NotImplementedError
