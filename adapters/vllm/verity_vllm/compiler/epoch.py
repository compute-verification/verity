"""The registered compiler: an epoch's advice in, its plans, circuit and blocks out, and the advice's length."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import sys
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from types import ModuleType

from ..advice import Arrive, Boundary, Close, Finish, Header, Record, Step, check_served, write
from ..errors import Refused
from verity.circuits.program import Program

from .circuit import Application, Emitted, Held, Prechecked, ReplayBlock, circuit, prechecked, replay_blocks
from .plan import EMPTY, Carry, Dispatch, Source, StepPlan, plan_step

PACKAGE = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, kw_only=True)
class Opening:
    """Replay block ``boundary.boundary``'s advice: the requests ``waiting`` at its boundary in arrival order, every
    request a step of it schedules, and the boundary that closes it, None for the following epoch's boundary 0."""

    boundary: Boundary
    waiting: tuple[Arrive, ...]
    requests: tuple[int, ...]
    closing: int | None


@dataclass(frozen=True, kw_only=True)
class Scheduled:
    """Step ``step.step``'s advice: its record, the requests ``joining`` before it and those ``finished`` after the
    step before."""

    step: Step
    joining: tuple[Arrive, ...]
    finished: frozenset[int]


class Compiler:
    """Fed one advice record at a time; ``pins`` are the engine pins serving must have armed, and ``advice_bits``
    the public cap on the advice's length. The epoch's advice is its records and the canonical advice its plans choose
    (`circuit.Emitted.advice`), a function of them, so committing the records commits it; its length counts both."""

    def __init__(self, dispatch: Dispatch, pins: Collection[str], advice_bits: int) -> None:
        self._configuration, self._dispatch = dispatch.configuration, dispatch
        self._pins, self._cap = tuple(pins), advice_bits
        self._bits = 0
        self._header: Header | None = None
        self._open: dict[int, Arrive] = {}
        self._prompts: dict[int, int] = {}
        self._written: dict[tuple[int, int | None, str, int], dict[int, list[tuple[int, Source]]]] = {}
        self._carry: Carry = EMPTY
        self._plans: dict[int, StepPlan] = {}
        self._boundaries: list[Boundary] = []
        self._waiting: list[tuple[Arrive, ...]] = []
        self._live: list[dict[int, None]] = []
        self._joining: list[Arrive] = []
        self._finished: set[int] = set()
        self._scheduled: dict[int, Scheduled] = {}
        self._next: int | None = None
        self._close: Close | None = None
        self._emitted: Emitted | None = None
        self._kernels_within: dict[int | tuple[tuple[int, int], ...], ReplayBlock | Application] = {}

    @property
    def header(self) -> Header:
        """Refused ``epoch-open`` before the header is fed."""
        if self._header is None:
            raise Refused("epoch-open", "no header was fed")
        return self._header

    def feed(self, record: Record) -> None:
        """Plan the record's step, if it is one. Refused before any coin: ``advice-malformed`` for a record out of
        order, ``setting-mismatch``, ``card-mismatch``, ``build-mismatch`` or ``pin-missing`` for a header that is not
        the configuration's, ``advice-too-long`` past ``advice_bits``."""
        if self._close is not None:
            raise Refused("advice-malformed", "a record after the close")
        if isinstance(record, Header):
            if self._header is not None:
                raise Refused("advice-malformed", "a second header")
            check_served(record, self._configuration, self._pins)
            self._header = record
            return
        if self._header is None:
            raise Refused("advice-malformed", f"a {type(record).__name__.lower()} record before the header")
        self._bits += 8 * len(write(record))
        if self._bits > self._cap:
            raise Refused("advice-too-long", f"{self._bits} bits of advice, the cap is {self._cap}")
        if isinstance(record, Boundary):
            self._at(record.before_step, "boundary")
            if record.boundary != len(self._boundaries):
                raise Refused("advice-malformed", f"boundary {record.boundary} after {len(self._boundaries)}")
            self._boundaries.append(record)
            self._waiting.append(tuple(self._open.values()))
            self._live.append({})
            self._joining, self._finished = [], set()
            self._next = record.before_step
            self._fold()
            self._carry = Carry(tokens=self._carry.tokens, caches=EMPTY.caches)
        elif isinstance(record, Arrive):
            self._at(record.before_step, "arrival")
            if record.request in self._open:
                raise Refused("advice-malformed", f"request {record.request} arrives twice")
            self._open[record.request] = record
            self._prompts[record.request] = record.prompt_tokens
            self._joining.append(record)
        elif not self._boundaries:
            raise Refused("advice-malformed", f"a {type(record).__name__.lower()} record before the first boundary")
        elif isinstance(record, Step):
            self._at(record.step, "step")
            plan, self._carry = plan_step(self._dispatch, self._open, record, len(self._boundaries) - 1, self._carry)
            self._plans[record.step] = plan
            self._scheduled[record.step] = Scheduled(step=record, joining=tuple(self._joining),
                                                     finished=frozenset(self._finished))
            self._live[-1].update(dict.fromkeys(self._open))
            self._joining, self._finished = [], set()
            self._next = record.step + 1
        elif isinstance(record, Finish):
            if self._open.pop(record.request, None) is None or record.after_step + 1 != self._next:
                raise Refused("advice-malformed", f"request {record.request} finishes after step {record.after_step}")
            self._finished.add(record.request)
        else:
            self._at(record.before_step, "close")
            self._close = record

    def _fold(self) -> None:
        """The cache rows the closing replay block wrote, each its last writer there, into the epoch's."""
        block = len(self._boundaries) - 2
        for key, rows in self._carry.caches.items():
            for position, source in rows.items():
                self._written.setdefault(key, {}).setdefault(position, []).append((block, source))

    def _at(self, step: int, what: str) -> None:
        if self._next is not None and step != self._next:
            raise Refused("advice-malformed", f"a {what} before step {step}, where step {self._next} is next")

    def plan(self, step: int) -> StepPlan:
        """The plan of step ``step``, which the replay aligns against. Refused ``values-unavailable`` for a step not fed."""
        if step not in self._plans:
            raise Refused("values-unavailable", f"step {step} was not fed")
        return self._plans[step]

    def scheduled(self, step: int) -> Scheduled:
        self.plan(step)
        return self._scheduled[step]

    def opening(self, boundary: int) -> Opening:
        """Refused ``values-unavailable`` for a boundary not fed."""
        if not 0 <= boundary < len(self._boundaries):
            raise Refused("values-unavailable", f"the advice has no boundary {boundary}")
        closing = boundary + 1 if boundary + 1 < len(self._boundaries) else None
        return Opening(boundary=self._boundaries[boundary], waiting=self._waiting[boundary],
                       requests=tuple(self._live[boundary]), closing=closing)

    def circuit(self) -> Program:
        """The epoch's Program. Refused ``epoch-open`` before the close is fed, ``advice-too-long`` where its canonical
        advice takes the advice past ``advice_bits``."""
        return self._emit().program

    def emitted(self) -> Emitted:
        """The epoch's program function, its replay blocks, applications and canonical advice, without the Program's
        build. Refused as `circuit` is."""
        return self._emit()

    @property
    def blocks(self) -> tuple[ReplayBlock | Application, ...]:
        """The replay blocks, then the applications in the root's order."""
        self._emit()
        return tuple(self._kernels_within.values())

    def held(self, block: ReplayBlock | Application) -> ReplayBlock | Application | None:
        """``block`` as the circuit holds it, None where it holds no such block."""
        self._emit()
        found = self._kernels_within.get(_key(block))
        return found if found == block else None

    @property
    def replay_blocks(self) -> tuple[ReplayBlock, ...]:
        """The replay blocks, from the boundaries and plans alone: known where the circuit is refused."""
        return replay_blocks(self._closed(), self._boundaries)

    def replay_block(self, boundary: int) -> ReplayBlock:
        blocks = self.replay_blocks
        if not 0 <= boundary < len(blocks):
            raise Refused("values-unavailable", f"replay block {boundary}")
        return blocks[boundary]

    def prechecked(self) -> Prechecked:
        """The epoch's calls held to the proof backend's precheck, from the plans alone."""
        return prechecked(self._closed())

    def _closed(self) -> list[StepPlan]:
        """The plans, in step order. Refused ``epoch-open`` before the close is fed."""
        if self._close is None:
            raise Refused("epoch-open", self._configuration.name)
        return [self._plans[s] for s in sorted(self._plans)]

    def _emit(self) -> Emitted:
        plans = self._closed()
        if self._emitted is None:
            held = Held(prompts=self._prompts, before=frozenset(a.request for a in self._waiting[0] if self._waiting),
                        written={k: {p: tuple(w) for p, w in v.items()} for k, v in self._written.items()})
            emitted = circuit(plans, self._boundaries, self._dispatch.registered, held)
            bits = self._bits + sum(c.width * c.count for runs in emitted.advice.values() for c in runs)
            if bits > self._cap:
                raise Refused("advice-too-long", f"{bits} bits of advice with its canonical choices, the cap is "
                                                 f"{self._cap}")
            self._emitted = emitted
            blocks: tuple[ReplayBlock | Application, ...] = (*self._emitted.replay_blocks,
                                                             *self._emitted.applications)
            self._kernels_within = {_key(b): b for b in blocks}
        return self._emitted


def _key(block: ReplayBlock | Application) -> int | tuple[tuple[int, int], ...]:
    return block.boundary if isinstance(block, ReplayBlock) else block.path


LIBRARIES = ("op_circuits", "verity.circuits", "verity.commitments")
"""The libraries whose source decides the circuit the compiler emits: the op circuits' Definitions, their statics'
rules and tables, the circuit language, and Core's proof-block precheck."""


def digest(dispatch: Dispatch) -> str:
    """The registered compiler's digest, SHA-512 in hex: over the source of this module's import closure, inside the
    package and into `LIBRARIES`, of every module defining a part of ``dispatch``, and the configuration and models it
    compiles for. Refused ``build-mismatch`` for a library module the closure imports that has no Python source here."""
    files = _closure(Path(__file__).resolve())
    held = set(files.values())
    for module in sorted({m.__name__: m for m in _defining(dispatch, set())}.values(), key=lambda m: m.__name__):
        path = Path(inspect.getfile(module)).resolve()
        if path not in held:
            held.add(path)
            files[str(path.relative_to(PACKAGE)) if path.is_relative_to(PACKAGE) else module.__name__] = path
    h = hashlib.sha512()
    for label, path in sorted(files.items()):
        h.update(label.encode() + b"\0" + path.read_bytes() + b"\0")
    h.update(repr((dispatch.configuration, dispatch.models)).encode())
    return h.hexdigest()


def _defining(value: object, seen: set[int]) -> Iterator[ModuleType]:
    """The modules, outside the standard library, that define ``value``'s functions and classes, through its fields."""
    if id(value) in seen or value is None or isinstance(value, (str, bytes, int, float, bool)):
        return
    seen.add(id(value))
    defined = value if inspect.isfunction(value) or inspect.isclass(value) else type(value)
    module = inspect.getmodule(defined)
    if module is not None and getattr(module, "__file__", None) and \
            module.__name__.split(".")[0] not in sys.stdlib_module_names:
        yield module
    if isinstance(value, Mapping):
        parts: list[object] = [*value.keys(), *value.values()]
    elif isinstance(value, (tuple, list, frozenset, set)):
        parts = list(value)
    elif is_dataclass(value) and not isinstance(value, type):
        parts = [getattr(value, f.name) for f in fields(value)]
    elif inspect.isfunction(value):
        parts = [_cell(c) for c in value.__closure__ or ()]
    else:
        parts = list(vars(value).values()) if hasattr(value, "__dict__") and not inspect.isclass(value) else []
    for part in parts:
        yield from _defining(part, seen)


def _cell(cell: object) -> object:
    try:
        return cell.cell_contents  # type: ignore[attr-defined]
    except ValueError:
        return None


def _closure(start: Path) -> dict[str, Path]:
    """Each source file the compiler imports, by its path in the package or its library module's name."""
    seen: dict[Path, str] = {}
    todo = [(start, str(start.relative_to(PACKAGE)))]
    while todo:
        path, label = todo.pop()
        if path in seen:
            continue
        seen[path] = label
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                names = [node.module] if node.module else [a.name for a in node.names]
                for name in names:
                    target = base.joinpath(*name.split("."))
                    found = [c for c in (target.with_suffix(".py"), target / "__init__.py") if c.is_file()]
                    if not found and node.module:
                        raise Refused("build-mismatch", f"{path} imports {'.' * node.level}{name}, which has no source")
                    todo.extend((c, str(c.relative_to(PACKAGE)) if c.is_relative_to(PACKAGE) else _module(c))
                                for c in found)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                named = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                members = [] if isinstance(node, ast.Import) else [f"{node.module}.{a.name}" for a in node.names]
                for module in named:
                    if module.startswith(LIBRARIES):
                        todo.extend((found, module) for found in [_source(module, True)] if found is not None)
                for module in members:
                    if module.startswith(LIBRARIES):
                        todo.extend((found, module) for found in [_source(module, False)] if found is not None)
    return {label: path for path, label in seen.items()}


def _source(module: str, needed: bool) -> Path | None:
    """``module``'s source file; None for a package without one or, unless ``needed``, a name that is no module (a
    member imported from its parent)."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError) as e:
        if needed:
            raise Refused("build-mismatch", f"the compiler imports {module}, which is not installed: {e}") from e
        return None
    if spec is None:
        if needed:
            raise Refused("build-mismatch", f"the compiler imports {module}, which is not installed")
        return None
    if spec.origin is None or spec.origin == "namespace":
        return None
    if not spec.origin.endswith(".py"):
        raise Refused("build-mismatch", f"the compiler imports {module} from {spec.origin}, which has no source")
    return Path(spec.origin)


def _module(path: Path) -> str:
    """The dotted name of a library file reached by a relative import inside the library."""
    parts = [path.stem] if path.name != "__init__.py" else []
    at = path.parent
    while (at / "__init__.py").is_file():
        parts.insert(0, at.name)
        at = at.parent
    return ".".join(parts)
