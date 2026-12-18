"""The registered compiler: an epoch's advice in, its plans, circuit and blocks out, and the advice's length."""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Collection, Sequence
from pathlib import Path

from verity.commitments.periods.interface import Circuit

from ..advice import Arrive, Boundary, Close, Finish, Header, Record, Step, served, write
from ..configuration import Configuration
from ..errors import Refused
from ..kernels.dispatch import Dispatch
from ..model.describe import Model
from ..model.weights import regions
from .circuit import Emitted, Instance, ReplayBlock, circuit
from .plan import EMPTY, Carry, StepPlan, plan_step

PACKAGE = Path(__file__).resolve().parent.parent


class Compiler:
    """Fed one advice record at a time; ``models`` are the configuration's model, one a rank, ``pins`` the engine
    pins serving must have armed, and ``advice_bits`` the public cap on the advice's length."""

    def __init__(self, configuration: Configuration, dispatch: Dispatch, models: Sequence[Model],
                 pins: Collection[str], advice_bits: int) -> None:
        self._configuration, self._dispatch, self._models = configuration, dispatch, tuple(models)
        self._pins, self._cap = tuple(pins), advice_bits
        self._bits = 0
        self._header: Header | None = None
        self._open: dict[int, Arrive] = {}
        self._carry: Carry = EMPTY
        self._plans: dict[int, StepPlan] = {}
        self._boundaries: list[Boundary] = []
        self._next: int | None = None
        self._close: Close | None = None
        self._emitted: Emitted | None = None

    def feed(self, record: Record) -> None:
        """Plan the record's step, if it is one. Refused before any coin: ``advice-malformed`` for a record out of
        order, ``setting-mismatch``, ``card-mismatch``, ``build-mismatch`` or ``pin-missing`` for a header that is not
        the configuration's, ``advice-over-cap`` past ``advice_bits``."""
        if self._close is not None:
            raise Refused("advice-malformed", "a record after the close")
        if isinstance(record, Header):
            if self._header is not None:
                raise Refused("advice-malformed", "a second header")
            served(record, self._configuration, self._pins)
            self._header = record
            return
        if self._header is None:
            raise Refused("advice-malformed", f"a {type(record).__name__.lower()} record before the header")
        self._bits += 8 * len(write(record))
        if self._bits > self._cap:
            raise Refused("advice-over-cap", f"{self._bits} bits of advice, the cap is {self._cap}")
        if isinstance(record, Boundary):
            self._at(record.before_step, "boundary")
            if record.boundary != len(self._boundaries):
                raise Refused("advice-malformed", f"boundary {record.boundary} after {len(self._boundaries)}")
            self._boundaries.append(record)
            self._next = record.before_step
            self._carry = Carry(tokens=self._carry.tokens, caches=EMPTY.caches)
        elif isinstance(record, Arrive):
            self._at(record.before_step, "arrival")
            if record.request in self._open:
                raise Refused("advice-malformed", f"request {record.request} arrives twice")
            self._open[record.request] = record
        elif not self._boundaries:
            raise Refused("advice-malformed", f"a {type(record).__name__.lower()} record before the first boundary")
        elif isinstance(record, Step):
            self._at(record.step, "step")
            plan, self._carry = plan_step(self._dispatch, self._models, self._open, record, len(self._boundaries) - 1,
                                          self._carry)
            self._plans[record.step] = plan
            self._next = record.step + 1
        elif isinstance(record, Finish):
            if self._open.pop(record.request, None) is None or record.after_step + 1 != self._next:
                raise Refused("advice-malformed", f"request {record.request} finishes after step {record.after_step}")
        else:
            self._at(record.before_step, "close")
            self._close = record

    def _at(self, step: int, what: str) -> None:
        if self._next is not None and step != self._next:
            raise Refused("advice-malformed", f"a {what} before step {step}, where step {self._next} is next")

    @property
    def advice_length(self) -> int:
        """The bits of advice fed so far, which are charged: every record after the header, in its one spelling."""
        return self._bits

    def plan(self, step: int) -> StepPlan:
        """The plan of step ``step``, which the replay aligns against. Refused ``unsupplied`` for a step not fed."""
        if step not in self._plans:
            raise Refused("unsupplied", f"step {step} was not fed")
        return self._plans[step]

    def circuit(self) -> Circuit:
        """The epoch's circuit. Refused ``epoch-open`` before the close is fed."""
        return self._emit().circuit

    def replay_block(self, boundary: int) -> ReplayBlock:
        for block in self._emit().replay_blocks:
            if block.boundary == boundary:
                return block
        raise Refused("unsupplied", f"replay block {boundary}")

    def instance(self, template: str, unit: int) -> Instance:
        """The call that is unit ``unit`` of template ``template``. Refused ``unsupplied`` for a unit the circuit
        lacks."""
        for got in self._emit().instances:
            if got.template == template and got.unit == unit:
                return got
        raise Refused("unsupplied", f"unit {unit} of template {template}")

    def _emit(self) -> Emitted:
        if self._close is None:
            raise Refused("epoch-open", self._configuration.name)
        if self._emitted is None:
            plans = [self._plans[s] for s in sorted(self._plans)]
            held = [region for model in self._models for region in regions(model)]
            self._emitted = circuit(self._configuration.name, plans, self._boundaries, held)
        return self._emitted


def digest(configuration: Configuration) -> str:
    """The registered compiler's digest, SHA-512 in hex: over the source of this module's import closure inside the
    package and the configuration it compiles for."""
    h = hashlib.sha512()
    for path in sorted(_closure(Path(__file__).resolve())):
        h.update(str(path.relative_to(PACKAGE)).encode() + b"\0" + path.read_bytes() + b"\0")
    h.update(repr(configuration).encode())
    return h.hexdigest()


def _closure(start: Path) -> set[Path]:
    seen: set[Path] = set()
    todo = [start]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                names = [node.module] if node.module else [a.name for a in node.names]
                for name in names:
                    target = base.joinpath(*name.split("."))
                    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
                        if candidate.is_file():
                            todo.append(candidate)
    return seen
