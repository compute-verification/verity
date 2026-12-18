"""A proof block's input and output values, read from the storage its aligned launches name."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from ..compiler.circuit import Instance
from ..compiler.plan import StepPlan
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
    and is left out. Refused ``unsupplied`` for an instance ``alignment`` does not cover."""
    raise NotImplementedError
