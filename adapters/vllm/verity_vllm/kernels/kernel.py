"""The plan's vocabulary: a launch's signature, the op-circuit calls it makes, and a kernel that predicts its launches."""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Protocol

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Layer, Model, SparseMLA
from ..model.weights import ScaleLayout
from ..pins import Pin


class Operation(enum.Enum):
    """What a model needs computed, before any kernel is chosen for it."""

    EMBEDDING = "embedding"
    RMSNORM = "rmsnorm"
    ADD_RMSNORM = "add_rmsnorm"
    LINEAR = "linear"
    BATCHED_LINEAR = "batched_linear"
    ROPE = "rope"
    ATTENTION = "attention"
    NORM_ROPE = "norm_rope"
    QUERY = "query"
    SPARSE_MLA = "sparse_mla"
    INDEXER = "indexer"
    ROUTER = "router"
    ROUTED_EXPERTS = "routed_experts"
    SHARED_EXPERTS = "shared_experts"
    ACTIVATION = "activation"
    ADD = "add"
    ALL_REDUCE = "all_reduce"
    ALL_REDUCE_RMSNORM = "all_reduce_rmsnorm"
    ALL_GATHER = "all_gather"
    DRAFT_NORM = "draft_norm"
    LOGITS = "logits"
    SAMPLE = "sample"
    ACCEPT = "accept"
    DRAFT_SELECT = "draft_select"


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
    """How a port's elements lie in its argument's storage; ``UNLOCATED``: in a KV cache's slots that no argument of
    the launch locates, which alignment refuses."""

    ROW_MAJOR = "row_major"
    CONTIGUOUS = "contiguous"
    TRANSPOSED = "transposed"
    UNLOCATED = "unlocated"


@dataclass(frozen=True, kw_only=True)
class Paged:
    """A port's rows in a KV cache's slots: the argument's dimension 0 counts blocks of as many slots as dimension
    ``dim`` has, and in a block's elements, in index order, slot ``i``'s row is the ``width`` elements from ``start + i *
    stride``. The rows' slots are read from the launch's argument ``slots``: a slot mapping's, one a launch row
    (`Rows.PER_TOKEN`); or under the port's window ``k``, whose first index is a position of a request and its second a
    column of the row, that position's slot in row ``tables[k]`` of the block table ``slots``."""

    slots: str
    dim: int
    start: int
    stride: int
    width: int
    tables: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class Canonical:
    """A hardware-decided order serving makes canonical, by the engine pin ``pin``."""

    pin: Pin


@dataclass(frozen=True, kw_only=True)
class Signature:
    """What one launch must show: ``constants`` its compile-time arguments, ``grid`` its grid (``()`` for a
    dispatcher op or a Python entry), ``writes`` the arguments it writes, ``scratch`` those it uses as workspace, and
    ``hardware_order`` how an order the hardware decides is accounted for, None where it decides none."""

    symbol: str
    entry: Entry
    constants: Mapping[str, int | bool | str]
    warps: int | None
    grid: tuple[int, ...]
    writes: tuple[str, ...]
    scratch: tuple[str, ...]
    hardware_order: Canonical | None


@dataclass(frozen=True, kw_only=True)
class Columns:
    """Within each row, ``count`` runs of ``width`` elements, ``stride`` apart, from element ``offset``."""

    offset: int
    width: int
    stride: int
    count: int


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
class Arg:
    """Where a port's value sits in its launch: the argument ``argument``, laid out by ``view``, holding ``holds``;
    ``rows`` a rule, or the windows of it the call reads, concatenated."""

    argument: str
    rows: Rows | tuple[Window, ...]
    view: ViewRule | Paged
    holds: Operand | Parameter


@dataclass(frozen=True, kw_only=True)
class Wired:
    """A port whose value is output ``port`` of call ``call`` of launch ``launch``, launches counted within one kernel's
    prediction."""

    launch: int
    call: int
    port: str


@dataclass(frozen=True, kw_only=True)
class Call:
    """One call of an op circuit's Definition, bound at ``statics``, with where each port's value sits; ``rows`` are
    the launch's rows (tokens, from 0) it computes, None for a call over whole values."""

    definition: FunctionDefinition
    statics: Mapping[str, StaticValue]
    inputs: Mapping[str, Arg | Wired]
    outputs: Mapping[str, Arg]
    rows: range | None


@dataclass(frozen=True, kw_only=True)
class Launch:
    signature: Signature
    calls: tuple[Call, ...]


@dataclass(frozen=True, kw_only=True)
class Shape:
    """All a kernel sees of one step: the ``spans`` it computes at ``layer`` (None outside the layers; the draft layer
    is ``len(model.layers)``), launched at ``launch_tokens`` tokens, in draft pass ``draft_pass`` (0 for the step's
    first pass), at vLLM's module ``module`` (its full name), ``features`` its (input, output) widths at the rank."""

    layer: int | None
    spans: tuple[Span, ...]
    launch_tokens: int
    draft_pass: int
    module: str
    features: tuple[int, int]


class Kernel(Protocol):
    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """The launches, in order, that compute this kernel's operation at ``shape``. Refused ``no-kernel`` where the
        shape or the layer is not one it computes."""
        ...


def pins(kernel: Kernel) -> frozenset[Pin]:
    """Every pin ``kernel``'s launches can name in a `Canonical` order: its class's ``PINS``, with the pins of each kernel
    it holds in a field. A `Chosen` kernel's choices are a function's, so a pinned kernel is never one of them."""
    named: set[Pin] = set(getattr(kernel, "PINS", ()))
    held: list[str] = [f.name for f in fields(kernel)] if is_dataclass(kernel) else []
    for name in held:
        value = getattr(kernel, name)
        named.update(*(pins(v) for v in (value if isinstance(value, tuple) else (value,)) if hasattr(v, "launches")))
    return frozenset(named)


class Over(enum.Enum):
    """The rows a one-launch kernel's call is applied to: every row of the launch, padding included, or the step's
    tokens."""

    LAUNCH = "launch"
    TOKENS = "tokens"


Statics = Callable[[Shape, Model, Configuration], Mapping[str, StaticValue]]


@dataclass(frozen=True, kw_only=True)
class Single:
    """A kernel that is one launch making one call."""

    signature: Signature
    definition: FunctionDefinition
    statics: Statics
    inputs: Mapping[str, Arg]
    outputs: Mapping[str, Arg]
    over: Over

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """A Triton launch's grid is one program a row of the launch."""
        signature = self.signature
        if signature.entry is Entry.TRITON:
            signature = replace(signature, grid=(shape.launch_tokens,))
        return (Launch(signature=signature, calls=(Call(
            definition=self.definition, statics=self.statics(shape, model, configuration), inputs=self.inputs,
            outputs=self.outputs, rows=rows(shape, self.over)),)),)


@dataclass(frozen=True, kw_only=True)
class Chosen:
    """One of several kernels, ``choose`` picking it from the shape: a library's tier, a route table, the world size."""

    choose: Callable[[Shape, Model, Configuration], Kernel]

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return self.choose(shape, model, configuration).launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class Held:
    """A kernel whose FP8 linears read their weight scales (each role's ``<role>_scales`` region) in ``scales``; a kernel
    not wrapped in one reads them as the checkpoint holds them, f32 blocks."""

    kernel: Kernel
    scales: ScaleLayout

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return self.kernel.launches(shape, model, configuration)


@dataclass(frozen=True, kw_only=True)
class Joined:
    """Kernels launched one after another at one shape: ``wires[i]`` maps an input port of part ``i`` to ``(j, port)``,
    output ``port`` of an earlier part ``j``."""

    parts: tuple[Kernel, ...]
    wires: tuple[Mapping[str, tuple[int, str]], ...]

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        built, outs = Builder(), list[dict[str, Wired]]()
        for part, wires in zip(self.parts, self.wires, strict=True):
            outs.append(built.add(part.launches(shape, model, configuration),
                                  {n: outs[j][p] for n, (j, p) in wires.items()}))
        return built.done()


def rows(shape: Shape, over: Over) -> range:
    return range(shape.launch_tokens if over is Over.LAUNCH else tokens(shape))


def tokens(shape: Shape) -> int:
    return sum(s.length for s in shape.spans)


def layer(model: Model, shape: Shape) -> Layer:
    """The layer ``shape`` computes, the draft layer at index ``len(model.layers)``."""
    if shape.layer is not None and 0 <= shape.layer < len(model.layers):
        return model.layers[shape.layer]
    if shape.layer == len(model.layers) and model.draft is not None:
        return model.draft
    raise Refused("no-kernel", f"layer {shape.layer} of a model of {len(model.layers)} layers")


def indexes(at: Layer, draft_pass: int) -> bool:
    """Whether a sparse-attention layer runs its own indexer in this pass: a layer that owns one does in the target
    pass and the first draft pass; later draft passes read the first pass's selection."""
    a = at.attention
    return isinstance(a, SparseMLA) and a.indexer.own and draft_pass <= 1


class Builder:
    """One prediction's launches as they are appended, each part's inputs wired to earlier parts' outputs."""

    def __init__(self) -> None:
        self.launches: list[Launch] = []

    def add(self, launches: tuple[Launch, ...], wires: Mapping[str, Wired] | None = None) -> dict[str, Wired]:
        """Appends ``launches``, every input of theirs named in ``wires`` read from there; their own `Wired` inputs are
        shifted past the launches before them. Returns each output port's place, its last call's that writes it."""
        base, made = len(self.launches), {}
        for i, launch in enumerate(launches):
            calls = tuple(replace(c, inputs={n: wires[n] if wires and n in wires else _shift(v, base)
                                             for n, v in c.inputs.items()}) for c in launch.calls)
            self.launches.append(replace(launch, calls=calls))
            for k, c in enumerate(calls):
                made.update({p: Wired(launch=base + i, call=k, port=p) for p in c.outputs})
        return made

    def done(self) -> tuple[Launch, ...]:
        return tuple(self.launches)


def _shift(v: Arg | Wired, base: int) -> Arg | Wired:
    return replace(v, launch=v.launch + base) if isinstance(v, Wired) else v


def relabel(launches: tuple[Launch, ...], prefix: str, operands: Mapping[str, str]) -> tuple[Launch, ...]:
    """``launches`` of a kernel run inside another: each parameter read under the submodule ``prefix``, each operand
    renamed by ``operands``."""
    def arg(a: Arg) -> Arg:
        if isinstance(a.holds, Parameter):
            return replace(a, holds=Parameter(name=prefix + a.holds.name))
        return replace(a, holds=replace(a.holds, name=operands.get(a.holds.name, a.holds.name)))
    return tuple(replace(launch, calls=tuple(replace(c, inputs={n: v if isinstance(v, Wired) else arg(v)
                                                                for n, v in c.inputs.items()},
                                                     outputs={n: arg(v) for n, v in c.outputs.items()})
                                             for c in launch.calls)) for launch in launches)
