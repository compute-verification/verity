"""The launches the second engine made, aligned against the plan: every call's ports located, or the first difference
refused."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..compiler.plan import StepPlan
from ..kernels.kernel import Entry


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
    """One launch the engine made that computes: a Triton launch, a dispatcher op that runs a kernel, or a Python
    entry; views, copies and allocations are not observed."""

    symbol: str
    entry: Entry
    constants: Mapping[str, int | bool | str]
    warps: int | None
    grid: tuple[int, ...]
    arguments: Mapping[str, Storage]


@dataclass(frozen=True, kw_only=True)
class CallId:
    """Call ``call`` of launch ``launch`` of rank ``rank``'s plan in step ``step``."""

    step: int
    rank: int
    launch: int
    call: int


@dataclass(frozen=True, kw_only=True)
class Alignment:
    """Every call of one rank's plan of one step, with the storage each of its ports is read from or written to."""

    step: int
    rank: int
    ports: Mapping[CallId, Mapping[str, Storage]]


def align(plan: StepPlan, rank: int, seen: Sequence[Observed]) -> Alignment:
    """Pair ``seen`` with rank ``rank``'s planned launches in order, holding each to its signature and each wired
    port to the storage its writer wrote, through aliasing views. Refused ``launch-diverged`` naming the step, rank and
    launch of the first difference, or a launch left over on either side."""
    raise NotImplementedError
