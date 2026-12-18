"""The engine's launches on one rank as observed: dispatcher ops, Triton launches and the build's Python entries."""

from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING

import numpy as np

from .align import Observed, Storage

if TYPE_CHECKING:
    import torch


class Observer:
    """While entered on rank ``rank``, records each launch that computes, in order, and keeps the storage of every
    argument so `read` can return it. Refused ``hook-site-missing`` on entry where a Python entry of ``build`` is not
    on the installed vLLM."""

    def __init__(self, build: str, rank: int) -> None:
        raise NotImplementedError

    def __enter__(self) -> Observer:
        raise NotImplementedError

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        raise NotImplementedError

    def launches(self) -> tuple[Observed, ...]:
        raise NotImplementedError

    def read(self, storage: Storage) -> np.ndarray:
        raise NotImplementedError

    def storage(self, tensor: torch.Tensor) -> Storage:
        raise NotImplementedError
