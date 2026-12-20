"""The plan's vocabulary: a launch's signature, the op-circuit calls it makes, and a kernel that predicts its launches."""

from __future__ import annotations

import enum
from collections.abc import Callable, Iterator, Mapping
from dataclasses import KW_ONLY, dataclass, field, fields, is_dataclass, replace
from typing import Protocol

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Layer, Model
from ..model.weights import ScaleLayout
from ..pins import Pin


class Entry(enum.Enum):
    """How a launch is observed: a dispatcher op, a Triton launch, or a Python entry no dispatcher call carries."""

    DISPATCHER = "dispatcher"
    TRITON = "triton"
    PYTHON = "python"


class Rows(enum.Enum):
    """Which tokens a port's value covers: one row a token, one value for every token, or the whole tensor."""

    PER_TOKEN = "per_token"
    SHARED = "shared"
    WHOLE = "whole"


class ViewRule(enum.Enum):
    """How a port's elements lie in its argument's storage; ``STRIDED``: in index order at any strides (a scale block
    laid out column by column); ``UNLOCATED``: in a KV cache's slots that no argument of the launch locates, which
    alignment refuses; ``UNSTORED``: in no argument, a value the engine computes and keeps nowhere, which alignment
    locates as nothing and the replay computes from the call's inputs, or, of an input, the plan's constants."""

    ROW_MAJOR = "row_major"
    CONTIGUOUS = "contiguous"
    STRIDED = "strided"
    UNLOCATED = "unlocated"
    UNSTORED = "unstored"


@dataclass(frozen=True, kw_only=True)
class Paged:
    """A port's rows in a KV cache's slots: the argument's dimension 0 counts blocks of as many slots as dimension
    ``dim`` has, and in a block's elements, in index order, slot ``i``'s row is the ``width`` elements from ``start + i *
    stride``. The rows' slots are read from the launch's argument ``slots``: a slot mapping's, one a launch row
    (`Rows.PER_TOKEN`); or under the port's window ``k``, whose first index is a position of a request and its second a
    column of the row, that position's slot in row ``tables[k]`` of the block table ``slots``; with ``direct``, of a
    table of slots, one a position, whose entry past the window, where it has one, is -1: the live rows are the
    window's, the rest padding. ``dtype``: the argument's bytes seen as elements of it, where the launch passes the
    cache as other elements (bytes)."""

    slots: str
    dim: int
    start: int
    stride: int
    width: int
    tables: tuple[int, ...]
    direct: bool = False
    dtype: str | None = None


@dataclass(frozen=True)
class Signature:
    """What one launch must show: ``writes`` the arguments it writes, ``constants`` its compile-time arguments,
    ``grid`` its grid (``()`` for a dispatcher op or a Python entry), ``scratch`` the arguments it uses as
    workspace and ``strides`` those of its constants that are a stride of an argument: by name, (argument, dimension)."""

    symbol: str
    entry: Entry
    _: KW_ONLY
    writes: tuple[str, ...]
    constants: Mapping[str, int | bool | str] = field(default_factory=dict)
    warps: int | None = None
    grid: tuple[int, ...] = ()
    scratch: tuple[str, ...] = ()
    strides: Mapping[str, tuple[str, int]] = field(default_factory=dict)


@dataclass(frozen=True, kw_only=True)
class Columns:
    """Within each row, ``count`` runs of ``width`` elements, ``stride`` apart, from element ``offset``."""

    offset: int
    width: int
    stride: int
    count: int


def column_runs(offset: int, width: int, stride: int = 0, count: int = 1) -> Columns:
    """``count`` runs of ``width`` elements from ``offset``, ``stride`` apart (``width`` where 0)."""
    return Columns(offset=offset, width=width, stride=stride or width, count=count)


@dataclass(frozen=True, kw_only=True)
class Operand:
    """An operation's input or output by name, which the plan wires between operations: whole, or its ``columns``
    where a port reads a column cut of it."""

    name: str
    columns: Columns | None = None


@dataclass(frozen=True, kw_only=True)
class Parameter:
    """The parameter ``name`` of the module the operation runs at (``weight``, ``weight_scale_inv``, ``bias``): read
    from the registered weights."""

    name: str


@dataclass(frozen=True, kw_only=True)
class Window:
    """Elements of an argument in its own index space: the box from ``start`` of extent ``size``, its dimensions read
    in the order ``order`` with those of extent 1 dropped, each index of the first read ``repeat`` times in a row (a
    token's row for each of its routed pairs). A port's sources name the box's elements once each."""

    start: tuple[int, ...]
    size: tuple[int, ...]
    order: tuple[int, ...]
    repeat: int


@dataclass(frozen=True, kw_only=True)
class Argument:
    """Where a port's value sits in its launch: the argument ``argument``, laid out by ``view``, holding ``holds`` of
    operation ``part`` of the run the kernel computes; ``rows`` a rule, or the windows of it the call reads,
    concatenated. ``launch``: the launch of the kernel's prediction whose arguments hold the port, where not the call's own: an input
    is read there as that launch began, an output as it ended. ``live``: an argument of that launch, read at the same
    moment, whose element at each window's first index counts the window's leading elements the engine wrote; the
    replay computes an output's elements past them from the call's inputs. ``bits``: each element's low ``bits`` bits
    are the port's element and the rest are zero, which reading it holds. ``joined``: arguments whose rows continue each
    row of ``argument``'s, in order, where the launch takes one row-wise port's column slices as separate arguments.
    ``rows_dim``: the argument's dimension that counts the port's rows, where not its first; the argument is read with
    it moved first. ``cut``: of each of the argument's rows, the port's columns, where it reads not the whole row.
    ``carried``: its sources reach it through launches outside the passes, which alignment does not follow; it holds
    each output piece of the step by value, row by row, as its writer's port held it as that launch ended."""

    argument: str
    rows: Rows | tuple[Window, ...]
    view: ViewRule | Paged
    holds: Operand | Parameter
    part: int = 0
    launch: int | None = None
    live: str | None = None
    bits: int | None = None
    joined: tuple[str, ...] = ()
    rows_dim: int = 0
    cut: Columns | None = None
    carried: bool = False


@dataclass(frozen=True, kw_only=True)
class ZeroPad:
    """A whole port filled with circuit constant zero, independent of all recorded values."""


@dataclass(frozen=True, kw_only=True)
class Advice:
    """Leaves of a port that the engine keeps nowhere and no call computes: advice, charged at their width. Each holds
    ``leaf``, the canonical choice the epoch's advice holds and the replay supplies: 0 unless the port's Definition
    constrains them, then a value that satisfies it."""

    leaf: int = 0


@dataclass(frozen=True, kw_only=True)
class Wired:
    """A port whose value is output ``port`` of the calls ``calls`` of launch ``launch``, concatenated, launches
    counted within one kernel's prediction, or of each its ``rows`` (counted from the call's first) and ``columns``;
    ``rest``: then, to the port's width, advice."""

    launch: int
    calls: tuple[int, ...]
    port: str
    rest: Advice | None = None
    rows: range | None = None
    columns: Columns | None = None


Place = Argument | Wired | Advice | ZeroPad
"""Where an input port's value comes from."""


def operand(argument: str, name: str, rows: Rows = Rows.PER_TOKEN, view: ViewRule | Paged = ViewRule.ROW_MAJOR,
            columns: Columns | None = None, *, launch: int | None = None, bits: int | None = None) -> Argument:
    """Argument ``argument`` holding the operation's operand ``name``, or its ``columns``."""
    return Argument(argument=argument, rows=rows, view=view, holds=Operand(name=name, columns=columns), launch=launch,
                    bits=bits)


def whole(argument: str, name: str) -> Argument:
    """Argument ``argument`` holding all of the operand ``name``, its elements in order."""
    return operand(argument, name, Rows.WHOLE, ViewRule.CONTIGUOUS)


def parameter(argument: str, name: str, view: ViewRule = ViewRule.CONTIGUOUS) -> Argument:
    """Argument ``argument`` holding parameter ``name`` of the operation's module."""
    return Argument(argument=argument, rows=Rows.SHARED, view=view, holds=Parameter(name=name))


@dataclass(frozen=True, kw_only=True)
class Call:
    """One call of an op circuit's Definition, bound at ``statics``, with where each port's value sits; ``rows`` are
    the launch's rows (tokens, from 0) it computes, None for a call over whole values. ``per_row``: the Definition is
    applied to each of ``rows`` alone, a `Rows.PER_TOKEN` or wired port one row of it; else once, to them all."""

    definition: FunctionDefinition
    statics: Mapping[str, StaticValue]
    inputs: Mapping[str, Place]
    outputs: Mapping[str, Argument]
    rows: range | None
    per_row: bool = True


@dataclass(frozen=True, kw_only=True)
class Gather:
    """A launch's copy of a paged cache's rows into argument ``into``, a row each: row ``i`` is position ``i - s[b]`` of
    the request ``b`` whose span of the argument ``starts`` (``s``) holds ``i``, at its slot in row ``b`` of the block
    table ``table``; in the bytes of that slot's block of argument ``cache`` (dimension 1 counting its slots), ``into``'s
    row of bytes from ``start + slot * stride``."""

    cache: str
    into: str
    table: str
    starts: str
    start: int
    stride: int


@dataclass(frozen=True, kw_only=True)
class Indexed:
    """A launch's copy of rows of argument ``source`` into argument ``into``: row ``i`` of it is row ``index[i]``, the
    argument ``index`` read as the launch began."""

    source: str
    into: str
    index: str


@dataclass(frozen=True, kw_only=True)
class Copied:
    """A launch's copy of the first ``rows`` rows of argument ``source`` into argument ``into``, row for row."""

    source: str
    into: str
    rows: int


@dataclass(frozen=True, kw_only=True)
class Launch:
    """``copies``: what a launch of no call copies, which alignment follows as copies."""

    signature: Signature
    calls: tuple[Call, ...]
    copies: tuple[Gather | Indexed | Copied, ...] = ()


@dataclass(frozen=True, kw_only=True)
class Invocation:
    """All a kernel sees of one step: the ``spans`` it computes at ``layer`` (None outside the layers; the draft layer
    is ``len(model.layers)``), launched at ``launch_tokens`` tokens, at vLLM's module ``module`` (its full name),
    ``features`` its (input, output) widths at the rank, ``operands`` the names its operations read and write; of a
    run's first operation. ``selected``: where the run reads an earlier pass's selection, each row's keys under it (its
    request's keys through the row that selected); empty where each row selects over its own keys."""

    layer: int | None
    spans: tuple[Span, ...]
    launch_tokens: int
    module: str
    features: tuple[int, int]
    operands: frozenset[str]
    selected: tuple[int, ...] = ()


class Kernel(Protocol):
    """What computes an operation, or a run of them, as launches. Beside its launches a kernel declares what serving
    it rests on, each read through the function of that name below, which also reads the kernels it holds in its
    fields:

    - ``PINS``, on its class: the pins that make canonical what its launches would leave to the hardware (`pins`);
    - ``VARIABLES``, on its class: the environment variables its launches depend on, which serving must state
      (`variables`);
    - ``REUSES``, on its class: the operands an earlier pass of the step wrote that a later pass's launch reads again in
      place of its own, each row's caches then read through `Invocation.selected` (`reuses`);
    - ``scales``, a field: the layout it reads a block-FP8 weight's scales in, where it reads any (`layouts`)."""

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """The launches, in order, that compute this kernel's operation at ``invocation``. Refused ``kernel-missing`` where the
        invocation or the layer is not one it computes."""
        ...


def within(kernel: Kernel) -> Iterator[Kernel]:
    """``kernel`` and each kernel it holds in a field, a `Selector`'s ``among`` included."""
    yield kernel
    names: list[str] = [f.name for f in fields(kernel)] if is_dataclass(kernel) else []
    for name in names:
        value = getattr(kernel, name)
        for v in value if isinstance(value, tuple) else (value,):
            if hasattr(v, "launches"):
                yield from within(v)


def pins(kernel: Kernel) -> frozenset[Pin]:
    return frozenset(p for k in within(kernel) for p in getattr(k, "PINS", ()))


def variables(kernel: Kernel) -> frozenset[str]:
    return frozenset(v for k in within(kernel) for v in getattr(k, "VARIABLES", ()))


def reuses(kernel: Kernel) -> frozenset[str]:
    return frozenset(o for k in within(kernel) for o in getattr(k, "REUSES", ()))


def layouts(kernel: Kernel) -> frozenset[ScaleLayout]:
    return frozenset(s for k in within(kernel) if (s := getattr(k, "scales", None)) is not None)


class CallRows(enum.Enum):
    """The rows a one-launch kernel's call is applied to: every row of the launch, padding included, or the step's
    tokens."""

    LAUNCH = "launch"
    TOKENS = "tokens"


Statics = Callable[[Invocation, Model, Configuration], Mapping[str, StaticValue]]


@dataclass(frozen=True, kw_only=True)
class SingleLaunch:
    """A kernel that is one launch making one call; ``grid`` its grid at an invocation where it is not the signature's,
    ``constants`` those of its constants the model or the invocation sets, ``scales`` the layout it reads a block-FP8
    weight's scales in, and ``per_row`` as a `Call`'s."""

    signature: Signature
    definition: FunctionDefinition
    statics: Statics
    inputs: Mapping[str, Argument]
    outputs: Mapping[str, Argument]
    over: CallRows
    grid: Callable[[Invocation], tuple[int, ...]] | None = None
    constants: Callable[[Invocation, Model, Configuration], Mapping[str, int | bool | str]] | None = None
    scales: ScaleLayout | None = None
    per_row: bool = True

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        signature = self.signature if self.grid is None else replace(self.signature, grid=self.grid(invocation))
        if self.constants is not None:
            signature = replace(signature, constants={**signature.constants,
                                                      **self.constants(invocation, model, configuration)})
        return (Launch(signature=signature, calls=(Call(
            definition=self.definition, statics=self.statics(invocation, model, configuration), inputs=self.inputs,
            outputs=self.outputs, rows=computed_rows(invocation, self.over), per_row=self.per_row),)),)


@dataclass(frozen=True, kw_only=True)
class Selector:
    """One of several kernels, ``choose`` picking it from the invocation: ``among`` them, or one it makes there, which
    declares nothing."""

    choose: Callable[[Invocation, Model, Configuration], Kernel]
    among: tuple[Kernel, ...] = ()

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return self.choose(invocation, model, configuration).launches(invocation, model, configuration)


@dataclass(frozen=True, kw_only=True)
class Chain:
    """Kernels launched one after another at one invocation: ``wires[i]`` maps an input port of part ``i`` to ``(j, port)``,
    output ``port`` of an earlier part ``j``."""

    parts: tuple[Kernel, ...]
    wires: tuple[Mapping[str, tuple[int, str]], ...]

    def launches(self, invocation: Invocation, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        built, outs = Builder(), list[dict[str, Wired]]()
        for part, wires in zip(self.parts, self.wires, strict=True):
            outs.append(built.add(part.launches(invocation, model, configuration),
                                  {n: outs[j][p] for n, (j, p) in wires.items()}))
        return built.done()


def computed_rows(invocation: Invocation, over: CallRows) -> range:
    return range(invocation.launch_tokens if over is CallRows.LAUNCH else tokens(invocation))


def tokens(invocation: Invocation) -> int:
    return sum(s.length for s in invocation.spans)


def layer(model: Model, index: int | None) -> Layer:
    """Decoder layer ``index``, the draft layer at ``len(model.layers)``."""
    if index is not None and 0 <= index < len(model.layers):
        return model.layers[index]
    if index == len(model.layers) and model.draft is not None:
        return model.draft
    raise Refused("kernel-missing", f"layer {index} of a model of {len(model.layers)} layers")


class Builder:
    """One prediction's launches as they are appended, each part's inputs wired to earlier parts' outputs."""

    def __init__(self) -> None:
        self.launches: list[Launch] = []

    def add(self, launches: tuple[Launch, ...], wires: Mapping[str, Wired] | None = None) -> dict[str, Wired]:
        """Appends ``launches``, every input of theirs named in ``wires`` read from there, unless it is already wired
        within them (a chain's later part reading an earlier one); their own `Wired` inputs are shifted past the launches
        before them. Returns each output port's place: every call of the last launch that writes it."""
        base, made = len(self.launches), {}
        for i, launch in enumerate(launches):
            moved = shifted(launch, base)
            calls = tuple(replace(c, inputs={n: wires[n] if wires and n in wires and not isinstance(v, Wired) else v
                                             for n, v in c.inputs.items()})
                          for c in moved.calls)
            self.launches.append(replace(moved, calls=calls))
            for p in dict.fromkeys(p for c in calls for p in c.outputs):
                made[p] = Wired(launch=base + i, calls=tuple(k for k, c in enumerate(calls) if p in c.outputs), port=p)
        return made

    def place(self, launch: Launch) -> int:
        """Appends ``launch`` as it is, its ports naming launches by their number in the prediction. Returns its number."""
        self.launches.append(launch)
        return len(self.launches) - 1

    @property
    def next(self) -> int:
        """The number the next launch appended gets."""
        return len(self.launches)

    def done(self) -> tuple[Launch, ...]:
        return tuple(self.launches)


def one_call(signature: Signature, definition: FunctionDefinition, statics: Mapping[str, StaticValue],
             inputs: Mapping[str, Place], outputs: Mapping[str, Argument], rows: range | None) -> Launch:
    return Launch(signature=signature, calls=(Call(definition=definition, statics=statics, inputs=inputs,
                                                   outputs=outputs, rows=rows),))


def _shift(v: Place, base: int) -> Place:
    if isinstance(v, (Advice, ZeroPad)) or isinstance(v, Argument) and v.launch is None:
        return v
    return replace(v, launch=v.launch + base)  # type: ignore[operator]


def shifted(launch: Launch, base: int, wired: bool = True) -> Launch:
    """``launch`` with every launch its ports name counted ``base`` further, its `Wired` ports' only with ``wired``: a
    kernel's prediction placed after ``base`` launches."""
    def move(v: Place) -> Place:
        return v if isinstance(v, Wired) and not wired else _shift(v, base)
    return replace(launch, calls=tuple(replace(c, inputs={n: move(v) for n, v in c.inputs.items()},
                                               outputs={n: move(v) for n, v in c.outputs.items()})  # type: ignore[misc]
                                       for c in launch.calls))


def relabel(launches: tuple[Launch, ...], prefix: str, operands: Mapping[str, str]) -> tuple[Launch, ...]:
    """``launches`` of a kernel run inside another: each parameter read under the submodule ``prefix``, each operand
    renamed by ``operands``."""
    def arg(a: Argument) -> Argument:
        if isinstance(a.holds, Parameter):
            return replace(a, holds=Parameter(name=prefix + a.holds.name))
        return replace(a, holds=replace(a.holds, name=operands.get(a.holds.name, a.holds.name)))
    return tuple(replace(launch, calls=tuple(replace(c, inputs={n: arg(v) if isinstance(v, Argument) else v
                                                                for n, v in c.inputs.items()},
                                                     outputs={n: arg(v) for n, v in c.outputs.items()})
                                             for c in launch.calls)) for launch in launches)
