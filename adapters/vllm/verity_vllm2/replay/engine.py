"""The second engine: built as the header says the served one was, restored from a boundary, run eagerly step by step."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from ..advice import Header, Step
from ..configuration import Configuration
from .align import Observed, Storage

if TYPE_CHECKING:
    from vllm import LLM


class SecondEngine(Protocol):
    def restore(self, boundary: Path) -> None:
        """Load the KV state and requests copied out at a boundary, and restart each request's generator from its
        seed."""
        ...

    def step(self, step: Step, prompts: Mapping[int, Sequence[int]]) -> tuple[tuple[Observed, ...], ...]:
        """Run ``step`` at its launch size, ``prompts`` the token ids of the requests that join in it; the launches
        each rank made, by rank."""
        ...

    def read(self, rank: int, storage: Storage) -> np.ndarray:
        ...

    def close(self) -> None:
        ...


class Engine:
    """vLLM, built from ``header`` with ``configuration``'s build, settings and environment, run without CUDA graphs at
    the served launch sizes. Refused ``build-mismatch`` where the installed vLLM is not the header's."""

    llm: LLM

    def __init__(self, header: Header, configuration: Configuration) -> None:
        raise NotImplementedError

    def restore(self, boundary: Path) -> None:
        raise NotImplementedError

    def step(self, step: Step, prompts: Mapping[int, Sequence[int]]) -> tuple[tuple[Observed, ...], ...]:
        raise NotImplementedError

    def read(self, rank: int, storage: Storage) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
