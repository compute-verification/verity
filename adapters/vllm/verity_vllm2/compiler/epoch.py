"""The registered compiler: an epoch's advice in, its plans, circuit and blocks out, and the advice's length."""

from __future__ import annotations

from collections.abc import Sequence

from verity.commitments.periods.interface import Circuit

from ..advice import Record
from ..configuration import Configuration
from ..kernels.dispatch import Dispatch
from ..model.describe import Model
from .circuit import Instance, ReplayBlock
from .plan import StepPlan


class Compiler:
    """Fed one advice record at a time; ``models`` are the configuration's model, one a rank, and ``advice_bits`` the
    public cap on the advice's length."""

    def __init__(self, configuration: Configuration, dispatch: Dispatch, models: Sequence[Model], advice_bits: int) -> None:
        raise NotImplementedError

    def feed(self, record: Record) -> None:
        """Plan the record's step, if it is one. Refused before any coin: ``advice-malformed`` for a record out of
        order, ``setting-mismatch``, ``card-mismatch``, ``build-mismatch`` or ``pin-missing`` for a header that is not
        the configuration's, ``advice-over-cap`` past ``advice_bits``."""
        raise NotImplementedError

    @property
    def advice_length(self) -> int:
        """The bits of advice fed so far, which are charged."""
        raise NotImplementedError

    def plan(self, step: int) -> StepPlan:
        """The plan of step ``step``, which the replay aligns against. Refused ``unsupplied`` for a step not fed."""
        raise NotImplementedError

    def circuit(self) -> Circuit:
        """The epoch's circuit. Refused ``epoch-open`` before the close is fed."""
        raise NotImplementedError

    def replay_block(self, boundary: int) -> ReplayBlock:
        raise NotImplementedError

    def instance(self, template: str, unit: int) -> Instance:
        """The call that is unit ``unit`` of template ``template``. Refused ``unsupplied`` for a unit the circuit
        lacks."""
        raise NotImplementedError


def digest(configuration: Configuration) -> str:
    """The registered compiler's digest, SHA-512 in hex: over the source of this module's import closure inside the
    package and the configuration it compiles for."""
    raise NotImplementedError
