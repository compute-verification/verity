"""A proof block's input and output values, read from the storage its aligned launches name."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from ..compiler.circuit import Instance
from ..compiler.plan import StepPlan
from .align import Alignment, Storage

Values = Mapping[str, np.ndarray]
"""A block's values by port: each an array of words, its Definition's leaves as unsigned integers."""


class Reader(Protocol):
    def read(self, storage: Storage) -> np.ndarray:
        """The bytes of ``storage`` as the engine held them when its launch ended."""
        ...


def instance_values(instance: Instance, plan: StepPlan, alignment: Alignment, reader: Reader) -> tuple[Values, Values]:
    """``instance``'s inputs then outputs, in its Definition's port order; a registered value is no value of the block
    and is left out. Refused ``unsupplied`` for an instance ``alignment`` does not cover."""
    raise NotImplementedError
