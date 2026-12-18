"""The plan's vocabulary: a launch's signature, the op-circuit calls it makes, and a kernel that predicts its launches."""

from __future__ import annotations

import enum
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

from verity.circuits.defs import FunctionDefinition, StaticValue

from ..advice import Span
from ..configuration import Configuration
from ..model.describe import Model


class Operation(enum.Enum):
    """What a model needs computed, before any kernel is chosen for it."""

    EMBEDDING = "embedding"
    RMSNORM = "rmsnorm"
    ADD_RMSNORM = "add_rmsnorm"
    LINEAR = "linear"
    BATCHED_LINEAR = "batched_linear"
    ROPE = "rope"
    ATTENTION = "attention"
    LATENT_CACHE = "latent_cache"
    SPARSE_MLA = "sparse_mla"
    INDEXER_KEYS = "indexer_keys"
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
    """How a port's elements lie in its argument's storage."""

    ROW_MAJOR = "row_major"
    CONTIGUOUS = "contiguous"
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
    hardware_order: Canonical | AsAdvice | None


@dataclass(frozen=True, kw_only=True)
class Operand:
    """An operation's input or output by its name in `OPERANDS`, which the plan wires between operations."""

    name: str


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
    view: ViewRule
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


@dataclass(frozen=True, kw_only=True)
class Single:
    """A kernel that is one launch making one call."""

    signature: Signature
    definition: FunctionDefinition
    statics: Callable[[Shape, Model], Mapping[str, StaticValue]]
    inputs: Mapping[str, Arg]
    outputs: Mapping[str, Arg]

    def launches(self, shape: Shape, model: Model, configuration: Configuration) -> tuple[Launch, ...]:
        raise NotImplementedError
