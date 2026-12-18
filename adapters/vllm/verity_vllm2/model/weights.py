"""The registered weights' layout at each rank: one region a checkpoint parameter, named from the parameter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .describe import Model


@dataclass(frozen=True, kw_only=True)
class Region:
    """``leaves`` words of ``leaf_bits`` bits each, rank ``rank``'s share of checkpoint parameter ``parameter``;
    ``name`` is stable across epochs, ``r<rank>/`` and the parameter's registered name."""

    name: str
    rank: int
    parameter: str
    leaf_bits: Literal[8, 16, 32]
    leaves: int


def regions(model: Model) -> tuple[Region, ...]:
    """Every region of ``model``'s rank, in the checkpoint's parameter order; the same for every epoch."""
    raise NotImplementedError


def region_of(model: Model, vllm_parameter: str) -> Region:
    """The region vLLM's parameter ``vllm_parameter`` is read from. Refused ``unmapped-parameter``."""
    raise NotImplementedError
