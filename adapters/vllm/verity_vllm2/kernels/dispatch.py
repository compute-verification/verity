"""Data: which kernel computes each operation on each card architecture and mode, or why none does."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ..configuration import Configuration, Mode
from ..model.describe import Model
from .kernel import Kernel, Operation


@dataclass(frozen=True, kw_only=True)
class NoKernel:
    """vLLM serves the operation here, and no op circuit computes it: ``why``, for the refusal."""

    why: str


@dataclass(frozen=True, kw_only=True)
class Choice:
    """One key, looked up exactly: the card's ``architecture``, ``mode``, ``operation`` and weight or cache
    ``format``. ``evidence`` names the op-circuit library's evidence that its Definitions compute the kernel on that
    architecture."""

    architecture: str
    mode: Mode
    operation: Operation
    format: str
    kernel: Kernel | NoKernel
    evidence: tuple[str, ...]


CHOICES: tuple[Choice, ...] = ()
"""Every choice; no two share a key."""


@dataclass(frozen=True)
class Dispatch:
    """The kernels of one configuration, every operation its model needs resolved before serving."""

    configuration: Configuration
    kernels: Mapping[tuple[Operation, str], Kernel]

    @classmethod
    def of(cls, configuration: Configuration, model: Model) -> Dispatch:
        """Refused ``no-kernel``, naming the operation and format, unless every operation ``model`` needs on
        ``configuration`` has a choice holding a kernel."""
        raise NotImplementedError

    def kernel(self, operation: Operation, format: str) -> Kernel:
        """Total over what `of` resolved: no card or mode argument, so one step cannot mix two cards' kernels."""
        raise NotImplementedError
