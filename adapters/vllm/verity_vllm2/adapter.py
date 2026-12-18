"""The adapter's interface with Core: what is registered, and each epoch's advice, circuit and block values."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from verity.commitments.periods.interface import Circuit

from .advice import Header
from .compiler.circuit import Instance, ReplayBlock
from .configuration import Configuration
from .model.weights import Region
from .replay.engine import SecondEngine
from .replay.values import Values

Block = ReplayBlock | Instance


@dataclass(frozen=True, kw_only=True)
class RegistrationInputs:
    """What is registered before an epoch: the compiler's digest, the cap on its advice in bits, and every rank's
    regions of the registered weights."""

    compiler: str
    advice_bits: int
    regions: tuple[Region, ...]


class Adapter:
    """vLLM serving ``configuration``, recording its epochs in ``store``; ``second_engine`` builds the engine that
    replays a block from the served engine's header."""

    def __init__(self, configuration: Configuration, store: Path,
                 second_engine: Callable[[Header, Configuration], SecondEngine], advice_bits: int) -> None:
        raise NotImplementedError

    @property
    def registration_inputs(self) -> RegistrationInputs:
        raise NotImplementedError

    def begin_epoch(self) -> Epoch:
        """The epoch serving records next. Refused ``epoch-open`` while one is open."""
        raise NotImplementedError


class Epoch:
    """One epoch in the store: ``advice`` is the advice's file."""

    advice: Path

    @property
    def circuit(self) -> Circuit:
        """Refused ``epoch-open`` before `end_epoch` returns."""
        raise NotImplementedError

    def end_epoch(self) -> None:
        """Stop serving at its next boundary, wait for the advice's close and compile it. Refused ``unsupplied``
        where serving ended without a close."""
        raise NotImplementedError

    def materialize_io(self, blocks: Iterable[Block]) -> dict[Block, tuple[Values, Values]]:
        """Each of ``blocks`` with its input and output values: a replay block's from the store, an instance's from a
        replay of its replay block. Refused ``unsupplied`` naming every block it cannot supply, rather than leave one
        out."""
        raise NotImplementedError

    def release_values(self) -> None:
        """Delete the epoch's values and replays; the advice and the circuit stay."""
        raise NotImplementedError
