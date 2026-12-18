"""The plan's vocabulary: a launch's signature, the op-circuit calls it makes, and a kernel that predicts its launches."""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Protocol

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..advice import Span
from ..configuration import Configuration
from ..errors import Refused
from ..model.describe import Layer, Model


class Operation(enum.Enum):
    """What a model needs computed, before any kernel is chosen for it."""

    EMBEDDING = "embedding"
    RMSNORM = "rmsnorm"
    ADD_RMSNORM = "add_rmsnorm"
    LINEAR = "linear"
    ACTIVATION = "activation"
    ROPE = "rope"
    ATTENTION = "attention"
    SPARSE_MLA = "sparse_mla"
    ROUTER = "router"
    ROUTED_EXPERTS = "routed_experts"
    SHARED_EXPERTS = "shared_experts"
    ALL_REDUCE = "all_reduce"
    ALL_REDUCE_RMSNORM = "all_reduce_rmsnorm"
    ALL_GATHER = "all_gather"
    DRAFT_NORM = "draft_norm"
    SAMPLE = "sample"
    DRAFT_SELECT = "draft_select"
    VERIFY = "verify"


class Entry(enum.Enum):
    """How a launch is observed: a dispatcher op, a Triton launch, or a Python entry no dispatcher call carries."""

    DISPATCHER = "dispatcher"
    TRITON = "triton"
    PYTHON = "python"


class Rows(enum.Enum):
    """Which rows a port's value covers: one row a call, one value for every call, or the whole tensor."""

    PER_TOKEN = "per_token"
    SHARED = "shared"
    WHOLE = "whole"


class ViewRule(enum.Enum):
    """How a port's elements lie in its argument's storage."""

    ROW_MAJOR = "row_major"
    CONTIGUOUS = "contiguous"
    TRANSPOSED = "transposed"
    PAGED = "paged"


class GridRule(enum.Enum):
    """How a launch's grid follows from its shape."""

    TOKENS = "tokens"
    HEADS = "heads"
    PERSISTENT = "persistent"


@dataclass(frozen=True, kw_only=True)
class Canonical:
    """A hardware-decided order serving makes canonical, by the engine pin ``pin``."""

    pin: str


@dataclass(frozen=True, kw_only=True)
class AsAdvice:
    """A hardware-decided order left as the hardware chose it, charged as ``bits`` bits of advice a launch."""

    bits: int


@dataclass(frozen=True, kw_only=True)
class Signature:
    """What one launch must show: ``constants`` its compile-time arguments, ``writes`` the arguments it writes,
    ``scratch`` those it uses as workspace, and ``hardware_order`` how an order the hardware decides is accounted for,
    None where it decides none."""

    symbol: str
    entry: Entry
    constants: Mapping[str, int | bool | str]
    warps: int | None
    grid: GridRule
    writes: tuple[str, ...]
    scratch: tuple[str, ...]
    hardware_order: Canonical | AsAdvice | None


@dataclass(frozen=True, kw_only=True)
class Arg:
    """Where a port's value sits in its launch: the argument ``argument``, laid out by ``view``."""

    argument: str
    rows: Rows
    view: ViewRule


@dataclass(frozen=True, kw_only=True)
class Wired:
    """A port whose value is output ``port`` of call ``call`` of launch ``launch``, launches counted within one kernel's
    prediction; a per-row call reads the same row of it. ``columns`` are the element ranges of that row it reads, in
    order, None for the whole row."""

    launch: int
    call: int
    port: str
    columns: tuple[range, ...] | None


@dataclass(frozen=True, kw_only=True)
class Call:
    """One call of an op circuit's Definition, bound at ``statics``, with where each port's value sits. ``rows`` are the
    rows of its arguments it is applied to, one instance a row, None for one instance over whole values; ``outputs`` are
    in the order of the Definition's return."""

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
    """All a kernel sees of one step: the ``spans`` it computes at ``layer`` (None outside the layers, the model's layer
    count for its draft layer), launched at ``launch_tokens`` tokens, in draft pass ``draft_pass`` (0 for the step's
    first pass); ``features`` the input and output width at the rank of an operation the layer does not fix (a linear's
    K and N, an activation's 2I and I), None for others."""

    layer: int | None
    spans: tuple[Span, ...]
    launch_tokens: int
    draft_pass: int
    features: tuple[int, int] | None


class Kernel(Protocol):
    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        """The launches, in order, that compute this kernel's operation at ``shape`` on ``configuration``. Refused
        ``no-kernel`` where the shape or the layer is not one it computes."""
        ...


class Over(enum.Enum):
    """The rows a one-launch kernel's call is applied to: every row of the launch, padding included; the step's tokens;
    one a request; or one call over whole values."""

    LAUNCH = "launch"
    TOKENS = "tokens"
    REQUESTS = "requests"
    WHOLE = "whole"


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
        return (Launch(signature=self.signature, calls=(Call(
            definition=self.definition, statics=self.statics(shape, model, configuration), inputs=self.inputs,
            outputs=self.outputs, rows=rows(shape, self.over)),)),)


@dataclass(frozen=True, kw_only=True)
class Chosen:
    """One of several kernels, ``choose`` picking it from the shape: a library's tier, a route table, the world size."""

    choose: Callable[[Shape, Model, Configuration], Kernel]

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        return self.choose(shape, model, configuration).launches(shape, model, configuration)


class ScaleLayout(enum.Enum):
    """How the loader holds an FP8 linear's weight scales: the checkpoint's f32 blocks, or UE8M0 byte rows."""

    F32_BLOCKS = "f32_blocks"
    UE8M0_ROWS = "ue8m0_rows"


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
        built, outs = Builder(), []
        for part, wires in zip(self.parts, self.wires, strict=True):
            outs.append(built.add(part.launches(shape, model, configuration),
                                  {n: outs[j][p] for n, (j, p) in wires.items()}))
        return built.done()


def rows(shape: Shape, over: Over) -> range | None:
    if over is Over.LAUNCH:
        return range(shape.launch_tokens)
    if over is Over.TOKENS:
        return range(tokens(shape))
    if over is Over.REQUESTS:
        return range(len(shape.spans))
    return None


def tokens(shape: Shape) -> int:
    return sum(s.length for s in shape.spans)


def keys(shape: Shape) -> tuple[int, ...]:
    """Each token's key count in span order: its position plus one."""
    return tuple(s.start + i + 1 for s in shape.spans for i in range(s.length))


def features(shape: Shape, what: str) -> tuple[int, int]:
    if shape.features is None:
        raise Refused("no-kernel", f"{what} at layer {shape.layer}: launched without its features")
    return shape.features


def layer(model: Model, shape: Shape) -> Layer:
    """The layer ``shape`` computes, the draft layer at index ``len(model.layers)``."""
    if shape.layer is not None and 0 <= shape.layer < len(model.layers):
        return model.layers[shape.layer]
    if shape.layer == len(model.layers) and model.draft is not None:
        return model.draft
    raise Refused("no-kernel", f"layer {shape.layer} of a model of {len(model.layers)} layers")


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
                made.update({p: Wired(launch=base + i, call=k, port=p, columns=None) for p in c.outputs})
        return made

    def done(self) -> tuple[Launch, ...]:
        return tuple(self.launches)


def cut(wired: Wired, *columns: range) -> Wired:
    return replace(wired, columns=columns)


def _shift(v: Arg | Wired, base: int) -> Arg | Wired:
    return replace(v, launch=v.launch + base) if isinstance(v, Wired) else v
