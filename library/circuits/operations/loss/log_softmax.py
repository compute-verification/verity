"""Log-softmax over a row: torch's CUDA kernel's pieces on bf16 logits widened to f32, and torch's CPU form as a reference.

    LogSoftmaxTileMax_v1{width}          (x: width/32 bf16) -> f32
    LogSoftmaxTileSumExp_v1{width}       (x: width/32 bf16, tile_max: 32 f32) -> f32
    LogSoftmaxGroupMax_v1{vectors}       (x: vectors x 4 bf16) -> f32
    LogSoftmaxGroupSumExp_v1{vectors}    (x: vectors x 4 bf16, max: f32) -> f32
    LogSoftmaxElement_v1                 (x: bf16, max, logsum: f32) -> f32
    ReferenceLogSoftmax_v1{width, format}    (x: width words of format) -> width words of format

The kernel is ``cunn_SoftMaxForward<4>`` on 1024 threads, ``width`` a multiple of 4,096 from 12,288: thread t's load k holds
columns 4(t + 1024k) + j, so the threads of warp w hold the *tile* w, columns 4096k + 128w + c in that order
(`tile_columns`). The max: each thread folds ``fmaxf`` from -FLT_MAX over its ``vectors`` = width / 4096 loads
(`LogSoftmaxGroupMax_v1`), then the warp's tree and the 32 warps' (`WarpReduceF32_v1{max}`): `LogSoftmaxTileMax_v1`. The sum: each
thread folds ``sum + expf(x - max)`` from +0 (`LogSoftmaxGroupSumExp_v1`, ``expf`` `ExpF32_v1{cuda_expf}`'s stages), then the
trees (`WarpReduceF32_v1{add}`): `LogSoftmaxTileSumExp_v1`, which reduces the 32 tiles' maxes itself. An element's log-probability
is ``(x - max) - logsum``, two FADDs. Every f32 NaN is 0x7FFFFFFF, nothing flushed. No Definition holds a row's whole
output: cross-entropy reads it only at the target (`cross_entropy`).

The reference is ``F.log_softmax(x, -1)`` in f32 reference arithmetic: m the max (``F32MaxRef_v1`` fold), d_i = RN(x_i - m),
s = sum of exp(d_i) from +0 in order, out_i = format(RN(d_i - log(s))).

The numpy reference is `log_softmax_reference`."""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import const_bits
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.mufu import mufu_ex2
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.math.float import WarpReduceF32, fmaxf
from operations.math.libdevice import ExpF32Reduction, ExpF32Scale, LogF32
from operations.math.words import word
from operations.reference import EXP, FORMATS, MAX, SUBTRACT, narrow, sum_f32, widen

__all__ = ["LogSoftmaxElement", "LogSoftmaxGroupMax", "LogSoftmaxGroupSumExp", "LogSoftmaxTileMax", "LogSoftmaxTileSumExp",
           "ReferenceLogSoftmax", "launch", "tile_columns", "tiles"]

BIT = BL.BIT
F32 = U32 = Array(32, BIT)
BF16 = Array(16, BIT)
NAN = fp.F32_NAN_PTX
#: ``std::numeric_limits<float>::lowest()``, the max's start
LOWEST = 0xFF7FFFFF
LANES, VECTOR, THREADS = 32, 4, 1024
#: the columns one load of the block covers
SPAN = VECTOR * THREADS
#: loads a thread: from 3 (below, torch runs its shared-memory kernel) to 1024 (a tile position's bound)
VECTORS = (3, 1 << 10)
TORCH = "exact-model-tested: torch's CUDA kernels on a cc 12.0 GPU, 0 mismatches"
_REFERENCE = "reference-defined: the evaluator is the definition; torch CPU agrees on a measured domain only"


_WARP_MAX = bind(WarpReduceF32, operation="max")
_WARP_SUM = bind(WarpReduceF32, operation="add")


def width_refusal(width: Any) -> str | None:
    lo, hi = VECTORS[0] * SPAN, VECTORS[1] * SPAN
    if isinstance(width, bool) or not isinstance(width, int) or not lo <= width <= hi or width % SPAN:
        return f"width = {width!r}: a multiple of {SPAN} from {lo} to {hi}, the block kernel's"
    return None


def refusal(b: dict) -> str | None:
    if b.get("width") is not None and (r := width_refusal(b["width"])):
        return r
    v = b.get("vectors")
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not VECTORS[0] <= v <= VECTORS[1]):
        return f"vectors = {v!r}: from {VECTORS[0]} to {VECTORS[1]}"
    return None


def checked(S: Any, refuse=refusal) -> Any:
    if r := refuse(vars(S)):
        raise ValueError(r)
    return S


def tile_columns(width: int, tile: int) -> list[int]:
    """The columns of a row's tile ``tile`` (warp ``tile``'s), in tile order: 4096k + 128 tile + c for k < width / 4096, c < 128."""
    return [SPAN * k + 128 * tile + c for k in range(width // SPAN) for c in range(128)]


def tiles(width: int, x: Coll) -> Coll:
    """Row x's 32 tiles in tile order (`tile_columns`), each one strided run."""
    L, run = BF16.leaves, LANES * VECTOR
    return Coll(Array(LANES, Array(width // LANES, BF16)),
                concat([strided_view(x, L * run * w, L * run, L * SPAN, 1, L * width // LANES) for w in range(LANES)]))


def tile_type(S) -> Array:
    return Array(checked(S).width // LANES, BF16)


# --- gates ---------------------------------------------------------------------------------------------------------------------

def add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=NAN)


def expf(C, x):
    """``expf``: `ExpF32_v1{cuda_expf}`'s stages, inline."""
    f, L = ExpF32Reduction.build(C, x)
    return ExpF32Scale.build(C, mufu_ex2(C, f), L)


def element(C, x, mx, ls):
    return add(C, add(C, fp.bf16_to_f32(x), fp.f32_neg(mx)), fp.f32_neg(ls))


def _group_max(C, *xs):
    m = const_bits(LOWEST, 32)
    for x in xs:
        m = fmaxf(C, m, fp.bf16_to_f32(x))
    return m


def _group_sum_exp(C, *w):
    xs, m = w[:-1], fp.f32_neg(w[-1])
    s = fp.f32_const(0)
    for x in xs:
        s = add(C, s, expf(C, add(C, fp.bf16_to_f32(x), m)))
    return s


# --- the pieces ----------------------------------------------------------------------------------------------------------------

def _group(S) -> Array:
    return Array(checked(S).vectors, Array(VECTOR, BF16))


def _group_view(x: Coll, width: int) -> Coll:
    return x.reshape(Array(width // SPAN, Array(LANES, Array(VECTOR, BF16))))


LogSoftmaxGroupMax = specialized(
    "LogSoftmaxGroupMax", 1, ("vectors",), lambda S: _group_max, lambda S: ((("x", _group(S)),), F32),
    doc="One thread's max: fmaxf from -FLT_MAX over its loads of 4 bf16 logits, in order.", refuse=refusal,
    conformance=TORCH)
LogSoftmaxGroupSumExp = specialized(
    "LogSoftmaxGroupSumExp", 1, ("vectors",), lambda S: _group_sum_exp,
    lambda S: ((("x", _group(S)), ("max", F32)), F32),
    doc="One thread's sum: sum + expf(x - max) from +0 over its loads of 4 bf16 logits, in order.", refuse=refusal,
    conformance=TORCH)


def _tile_max(B, S, x):
    groups = B.batch(bind(LogSoftmaxGroupMax, vectors=S.width // SPAN), _group_view(x, S.width), axes=(1,))
    return B.call(_WARP_MAX, groups)


def _tile_sum_exp(B, S, x, tile_max):
    mx = B.call(_WARP_MAX, tile_max)
    groups = B.batch(bind(LogSoftmaxGroupSumExp, vectors=S.width // SPAN), _group_view(x, S.width), mx, axes=(1, None))
    return B.call(_WARP_SUM, groups)


LogSoftmaxTileMax = CompositeDefinition(
    "LogSoftmaxTileMax", 1, ("width",), lambda S: ((("x", tile_type(S)),), F32), _tile_max,
    doc="A tile's max in a row of width logits: LogSoftmaxGroupMax on each thread's logits, then WarpReduceF32_v1{max}.",
    conformance=TORCH, refuse=refusal)
LogSoftmaxTileSumExp = CompositeDefinition(
    "LogSoftmaxTileSumExp", 1, ("width",), lambda S: ((("x", tile_type(S)), ("tile_max", Array(LANES, F32))), F32),
    _tile_sum_exp,
    doc="A tile's sum: the row's max (WarpReduceF32_v1{max} of the 32 tiles'), LogSoftmaxGroupSumExp on each thread's logits, then "
        "WarpReduceF32_v1{add}.", conformance=TORCH, refuse=refusal)
LogSoftmaxElement = definition(
    "LogSoftmaxElement", 1, element, (("x", BF16), ("max", F32), ("logsum", F32)), F32,
    doc="One logit's log-probability: (f32(x) - max) - logsum, two FADDs.", conformance=TORCH)


# --- the reference -------------------------------------------------------------------------------------------------------------

def _reference(B, S, x):
    xf = widen(B, x, S.format)
    m = xf[0]
    for i in range(1, S.width):
        m = B.call(MAX, m, xf[i])
    d = B.batch(SUBTRACT, xf, m, axes=(0, None))
    e = B.batch(EXP, d, axes=(0,))
    s = sum_f32(B, [e[i] for i in range(S.width)])
    return narrow(B, B.batch(SUBTRACT, d, B.call(word(LogF32, routine="correctly_rounded"), s), axes=(0, None)), S.format)


def _reference_signature(S):
    if S.format not in FORMATS or isinstance(S.width, bool) or not isinstance(S.width, int) or S.width < 1:
        raise ValueError(f"ReferenceLogSoftmax: width >= 1 and format one of {sorted(FORMATS)}, got {S.width!r}, {S.format!r}")
    t = Array(S.width, FORMATS[S.format])
    return (("x", t),), t


ReferenceLogSoftmax = CompositeDefinition(
    "ReferenceLogSoftmax", 1, ("width", "format"), _reference_signature, _reference,
    doc="F.log_softmax(x, -1) in f32 reference arithmetic: (x_i - max) - log(sum exp(x_i - max)), the sum from +0 in order, "
        "one format rounding.", conformance=_REFERENCE)


# --- the launch rule -----------------------------------------------------------------------------------------------------------

def launch(shape: tuple[int, ...], dtype: str, *, device: str, half_to_float: bool = False) -> Any:
    """The bound Definition the tracer emits for ``aten._log_softmax`` over the last axis of an input of ``shape`` and
    ``dtype`` ("float32", "bfloat16") on the CPU: `ReferenceLogSoftmax_v1` a row. On CUDA the kernel's output is read only
    by cross-entropy (`cross_entropy.launch`)."""
    f = {"float32": "f32", "bfloat16": "bf16"}.get(dtype)
    if device != "cpu" or half_to_float or f is None:
        raise ValueError(f"_log_softmax on {device} of {dtype} (half_to_float {half_to_float}): the reference takes an f32 or "
                         "bf16 input on the CPU; on CUDA it is cross-entropy's (cross_entropy.launch)")
    return bind(ReferenceLogSoftmax, width=shape[-1], format=f)
