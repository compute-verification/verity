"""The collectives across ranks: all-reduce alone, and fused with the norm after it."""

from __future__ import annotations

from dataclasses import dataclass

from ..model.describe import Model
from .kernel import Launch, Shape


@dataclass(frozen=True, kw_only=True)
class AllReduce:
    """A rank's launch of the sum over ranks; the slices it receives from other ranks are wired, not computed."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError


@dataclass(frozen=True, kw_only=True)
class AllReduceRmsNorm:
    """The all-reduce fused with the residual add and RMS norm that follow it."""

    def launches(self, shape: Shape, model: Model) -> tuple[Launch, ...]:
        raise NotImplementedError
