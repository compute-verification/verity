"""Cross-entropy in training: log-softmax over a row of logits, the negative log-likelihood loss over the rows, and their
backward, as torch's CUDA kernels compute them on bf16 logits widened to f32; and log-softmax as torch's CPU computes it.

    CrossEntropyRow_v1{width}                 (x: width bf16, target: u32) -> (max, logsum, log_probability: f32)
    NllLoss_v1{rows, width, reduction}        (log_probability: rows f32, target: rows u32) -> (loss, total_weight: f32)
    NllLossBackward_v1{reduction}             mean: (gradient, total_weight: f32) -> f32; sum: (gradient: f32) -> f32
    CrossEntropyRowBackward_v1{width}         (x: width bf16, target: u32, max, logsum, gradient: f32) -> width bf16
    ReferenceLogSoftmax_v1{width, format}     (x: width words of format) -> width words of format

Every f32 NaN is 0x7FFFFFFF, every rounding to bf16 F2FP's (NaN 0x7FFF), nothing flushed. A target is valid when below
``width`` unsigned (torch's ``ignore_index`` -100 is not). ``reduction`` is "mean" or "sum".

**A row's forward** is ``cunn_SoftMaxForward<4>`` on 1024 threads, ``width`` a multiple of 4,096 from 12,288: thread t's load k
holds columns 4(t + 1024k) + j, so the threads of warp w hold the *tile* w, columns 4096k + 128w + c in that order
(`tile_columns`). The max: each thread folds ``fmaxf`` from -FLT_MAX over its ``vectors`` = width / 4096 loads
(`LogSoftmaxGroupMax_v1`), then the warp's tree and the 32 warps' (``WarpReduceMax``): `LogSoftmaxTileMax_v1`. The sum: each
thread folds ``sum + expf(x - max)`` from +0 (`LogSoftmaxGroupSumExp_v1`, ``expf`` `ExpF32_v1{cuda_expf}`'s stages), then the
trees (``WarpReduceSum``): `LogSoftmaxTileSumExp_v1`, which reduces the 32 tiles' maxes itself. `CrossEntropyRowEnd_v1` reduces
both, takes ``logsum = logf(sum)`` (`LogF32_v1{cuda_logf}`) and the target's ``(x_t - max) - logsum``
(`LogSoftmaxElement_v1`), x_t `Gather_v1{rows=width, format="bf16"}` of the row (0x7FFF for an invalid target).

**The loss** is ``nll_loss_forward_reduce_cuda_kernel_2d`` on T = clamp(2^round(log2(rows // 16)), 32, 1024) threads: thread t
subtracts the log-probability of each valid row t, t + T, ...; a stride tree sums them; the loss is ``sum / total_weight``
(mean) or ``sum``, total_weight the count of valid targets. Its backward is ``-(gradient / total_weight)`` (mean) or
``-gradient``.

**A row's backward** writes ``gI_j = bf16(fma(-expf(out_j), s, gO_j))``, gO the gradient at the target and +0 elsewhere,
s = +0 + gradient (+0 for an invalid target), ``out_j`` the forward's ``(x_j - max) - logsum`` recomputed
(`CrossEntropyElementBackward_v1`). `CrossEntropyTargets_v1` places the target in its tile (0xFFFFFFFF in the others) and
gives s; `CrossEntropyTileBackward_v1` decodes the position (`TopKOneHot_v1`) and runs the element on each of its tile's logits.

**The reference** is ``F.log_softmax(x, -1)`` in f32 reference arithmetic: m the max (``F32MaxRef_v1`` fold), d_i = RN(x_i -
m), s = sum of exp(d_i) from +0 in order, out_i = format(RN(d_i - log(s))).

The reference is `loss_reference`."""
from __future__ import annotations

import math
from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ZERO, and_reduce, const_bits, mux
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.mufu import mufu_ex2
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.refs import Coll, concat, strided_view
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import ref_prims as RP
from op_circuits.registry.torch_loss import WarpReduceMax, WarpReduceSum
from operations.math.libdevice import ExpF32Reduction, ExpF32Scale, LogF32
from operations.moe.router import _fmaxf
from operations.reference import FORMATS, _narrow, _sum, _widen
from operations.select.gather import Gather
from operations.select.topk import TopKOneHot, popcount

__all__ = ["FORMATS", "REDUCTIONS", "CrossEntropyElementBackward", "CrossEntropyRow", "CrossEntropyRowBackward",
           "CrossEntropyRowEnd", "CrossEntropyTargets", "CrossEntropyTileBackward", "LogSoftmaxElement", "LogSoftmaxGroupMax",
           "LogSoftmaxGroupSumExp", "LogSoftmaxTileMax", "LogSoftmaxTileSumExp", "NllLoss", "NllLossBackward",
           "ReferenceLogSoftmax", "launch", "nll_threads", "tile_columns"]

BIT = BL.BIT
F32 = U32 = Array(32, BIT)
BF16 = Array(16, BIT)
_NAN = fp.F32_NAN_PTX
#: ``std::numeric_limits<float>::lowest()``, the max's start
LOWEST = 0xFF7FFFFF
#: a tile position no logit has: the target is not in the tile
NO_POSITION = 0xFFFFFFFF
LANES, VECTOR, THREADS = 32, 4, 1024
#: the columns one load of the block covers
SPAN = VECTOR * THREADS
#: loads a thread: from 3 (below, torch runs its shared-memory kernel) to 1024 (a tile position's bound)
VECTORS = (3, 1 << 10)
ROWS = (16, 1 << 24)
REDUCTIONS = ("mean", "sum")
_TORCH = "exact-model-tested: torch's CUDA kernels on a cc 12.0 GPU, 0 mismatches"
_REFERENCE = "reference-defined: the evaluator is the definition; torch CPU agrees on a measured domain only"


# --- the statics ---------------------------------------------------------------------------------------------------------------

def _width_refusal(width: Any) -> str | None:
    lo, hi = VECTORS[0] * SPAN, VECTORS[1] * SPAN
    if isinstance(width, bool) or not isinstance(width, int) or not lo <= width <= hi or width % SPAN:
        return f"width = {width!r}: a multiple of {SPAN} from {lo} to {hi}, the block kernel's"
    return None


def _refusal(b: dict) -> str | None:
    if "width" in b and b["width"] is not None and (r := _width_refusal(b["width"])):
        return r
    v = b.get("vectors")
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or not VECTORS[0] <= v <= VECTORS[1]):
        return f"vectors = {v!r}: from {VECTORS[0]} to {VECTORS[1]}"
    r = b.get("rows")
    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or not ROWS[0] <= r <= ROWS[1]):
        return f"rows = {r!r}: from {ROWS[0]} to {ROWS[1]}, the reduce kernel's"
    if b.get("reduction") is not None and b["reduction"] not in REDUCTIONS:
        return f"reduction = {b['reduction']!r}: one of {REDUCTIONS}"
    return None


def _checked(S: Any) -> Any:
    if r := _refusal(vars(S)):
        raise ValueError(r)
    return S


def nll_threads(rows: int) -> int:
    """``nll_loss_threads(rows)``: clamp(2^round(log2(rows // 16)), 32, 1024), ``std::round`` taking halves away from zero."""
    return min(max(1 << math.floor(math.log2(rows // 16) + 0.5), 32), 1024)


def tile_columns(width: int, tile: int) -> list[int]:
    """The columns of a row's tile ``tile`` (warp ``tile``'s), in tile order: 4096k + 128 tile + c for k < width / 4096, c < 128."""
    return [SPAN * k + 128 * tile + c for k in range(width // SPAN) for c in range(128)]


# --- gates ---------------------------------------------------------------------------------------------------------------------

def _add(C, a, b):
    return fp.f32_add(C, a, b, nan_word=_NAN)


def _expf(C, x):
    """``expf``: `ExpF32_v1{cuda_expf}`'s stages, inline."""
    f, L = ExpF32Reduction.build(C, x)
    return ExpF32Scale.build(C, mufu_ex2(C, f), L)


def _group_max(C, *xs):
    m = const_bits(LOWEST, 32)
    for x in xs:
        m = _fmaxf(C, m, fp.bf16_to_f32(x))
    return m


def _group_sum_exp(C, *w):
    xs, m = w[:-1], fp.f32_neg(w[-1])
    s = fp.f32_const(0)
    for x in xs:
        s = _add(C, s, _expf(C, _add(C, fp.bf16_to_f32(x), m)))
    return s


def _element(C, x, mx, ls):
    return _add(C, _add(C, fp.bf16_to_f32(x), fp.f32_neg(mx)), fp.f32_neg(ls))


def _nll(C, S, *w):
    lp, t = w[:S.rows], w[S.rows:]
    T = nll_threads(S.rows)
    valid = [gt_u(C, const_bits(S.width, 32), x) for x in t]
    sh = [fp.f32_const(0)] * T
    for i in range(S.rows):
        sh[i % T] = mux(C, valid[i], _add(C, sh[i % T], fp.f32_neg(lp[i])), sh[i % T])
    stride = T // 2
    while stride:
        sh = [_add(C, sh[i], sh[i + stride]) for i in range(stride)] + sh[2 * stride:]
        stride //= 2
    n = popcount(C, valid)
    tw = fp.s32_to_f32(C, list(n) + [ZERO] * (32 - len(n)))
    return [fp.f32_div(C, sh[0], tw, nan_word=_NAN) if S.reduction == "mean" else sh[0], tw]


def _nll_backward(C, S, g, *tw):
    return fp.f32_neg(fp.f32_div(C, g, tw[0], nan_word=_NAN) if S.reduction == "mean" else g)


def _targets(C, S, t, g):
    """Tile (t >> 7) mod 32's position 128k + (t mod 128), k = t >> 12, NO_POSITION in the others; s = +0 + g. An invalid t:
    NO_POSITION everywhere and s = +0."""
    valid = gt_u(C, const_bits(S.width, 32), t)
    pos = list(t[:7]) + list(t[12:]) + [ZERO] * 5
    w = t[7:12]
    out = []
    for k in range(LANES):
        here = C.AND(valid, and_reduce(C, [b if (k >> i) & 1 else NOT(b) for i, b in enumerate(w)]))
        out.append(mux(C, here, pos, const_bits(NO_POSITION, 32)))
    return out + [[C.AND(valid, b) for b in _add(C, fp.f32_const(0), g)]]


def _element_backward(C, x, hit, mx, ls, s, g):
    e = _expf(C, _element(C, x, mx, ls))
    go = [C.AND(hit[0], b) for b in g]
    return fp.f32_to_bf16(C, fp.f32_fma(C, fp.f32_neg(e), s, go, nan_word=_NAN), W.BF16_NAN_F2FP)


# --- the pieces ----------------------------------------------------------------------------------------------------------------

def _tile(S) -> Array:
    return Array(_checked(S).width // LANES, BF16)


def _group(S) -> Array:
    return Array(_checked(S).vectors, Array(VECTOR, BF16))


def _group_view(x: Coll, width: int) -> Coll:
    return x.reshape(Array(width // SPAN, Array(LANES, Array(VECTOR, BF16))))


LogSoftmaxGroupMax = specialized(
    "LogSoftmaxGroupMax", 1, ("vectors",), lambda S: _group_max, lambda S: ((("x", _group(S)),), F32),
    doc="One thread's max: fmaxf from -FLT_MAX over its loads of 4 bf16 logits, in order.", refuse=_refusal,
    conformance=_TORCH)
LogSoftmaxGroupSumExp = specialized(
    "LogSoftmaxGroupSumExp", 1, ("vectors",), lambda S: _group_sum_exp,
    lambda S: ((("x", _group(S)), ("max", F32)), F32),
    doc="One thread's sum: sum + expf(x - max) from +0 over its loads of 4 bf16 logits, in order.", refuse=_refusal,
    conformance=_TORCH)


def _tile_max(B, S, x):
    groups = B.batch(bind(LogSoftmaxGroupMax, vectors=S.width // SPAN), _group_view(x, S.width), axes=(1,))
    return B.call(WarpReduceMax, groups)


def _tile_sum_exp(B, S, x, tile_max):
    mx = B.call(WarpReduceMax, tile_max)
    groups = B.batch(bind(LogSoftmaxGroupSumExp, vectors=S.width // SPAN), _group_view(x, S.width), mx, axes=(1, None))
    return B.call(WarpReduceSum, groups)


LogSoftmaxTileMax = CompositeDefinition(
    "LogSoftmaxTileMax", 1, ("width",), lambda S: ((("x", _tile(S)),), F32), _tile_max,
    doc="A tile's max in a row of width logits: LogSoftmaxGroupMax on each thread's logits, then WarpReduceMax.",
    conformance=_TORCH, refuse=_refusal)
LogSoftmaxTileSumExp = CompositeDefinition(
    "LogSoftmaxTileSumExp", 1, ("width",), lambda S: ((("x", _tile(S)), ("tile_max", Array(LANES, F32))), F32),
    _tile_sum_exp,
    doc="A tile's sum: the row's max (WarpReduceMax of the 32 tiles'), LogSoftmaxGroupSumExp on each thread's logits, then "
        "WarpReduceSum.", conformance=_TORCH, refuse=_refusal)
LogSoftmaxElement = definition(
    "LogSoftmaxElement", 1, _element, (("x", BF16), ("max", F32), ("logsum", F32)), F32,
    doc="One logit's log-probability: (f32(x) - max) - logsum, two FADDs.", conformance=_TORCH)

_LOGF = bind(LogF32, routine="cuda_logf")


def _row_end(B, S, tile_max, tile_sum, x_target):
    mx = B.call(WarpReduceMax, tile_max)
    ls = B.call(_LOGF, B.call(WarpReduceSum, tile_sum))
    lp = B.call(LogSoftmaxElement, x_target, mx, ls)
    return Coll(Tuple(F32, F32, F32), concat([mx.refs, ls.refs, lp.refs]))


CrossEntropyRowEnd = CompositeDefinition(
    "CrossEntropyRowEnd", 1, (),
    lambda S: ((("tile_max", Array(LANES, F32)), ("tile_sum", Array(LANES, F32)), ("x_target", BF16)),
               Tuple(F32, F32, F32)), _row_end,
    doc="(max, logsum, the target's log-probability) from the 32 tiles' maxes and sums: WarpReduceMax, WarpReduceSum, "
        "LogF32{cuda_logf}, LogSoftmaxElement.", conformance=_TORCH)


def _nll_signature(S):
    S = _checked(S)
    return (("log_probability", Array(S.rows, F32)), ("target", Array(S.rows, U32))), Tuple(F32, F32)


def _nll_backward_signature(S):
    S = _checked(S)
    return (("gradient", F32),) + ((("total_weight", F32),) if S.reduction == "mean" else ()), F32


NllLoss = specialized(
    "NllLoss", 1, ("rows", "width", "reduction"), lambda S: lambda C, *w: _nll(C, S, *w), _nll_signature,
    doc="The loss over rows: each thread's sum - log_probability over its valid rows, the stride tree, then (mean ? sum / "
        "total_weight : sum, total_weight), total_weight the count of valid targets.", refuse=_refusal, conformance=_TORCH)
NllLossBackward = specialized(
    "NllLossBackward", 1, ("reduction",), lambda S: lambda C, *w: _nll_backward(C, S, *w), _nll_backward_signature,
    doc="The loss's gradient at each valid target: -(mean ? gradient / total_weight : gradient).", refuse=_refusal,
    conformance=_TORCH)
CrossEntropyTargets = specialized(
    "CrossEntropyTargets", 1, ("width",), lambda S: lambda C, t, g: _targets(C, S, t, g),
    lambda S: ((("target", U32), ("gradient", F32)), Tuple(Array(LANES, U32), F32)),
    doc="A row's target as each tile reads it: its position in its tile, 0xFFFFFFFF in the others (all 32 for an invalid "
        "target), and the row's gradient sum +0 + gradient (+0 for an invalid target).", refuse=_refusal, conformance=_TORCH)
CrossEntropyElementBackward = definition(
    "CrossEntropyElementBackward", 1, _element_backward,
    (("x", BF16), ("hit", BIT), ("max", F32), ("logsum", F32), ("sum", F32), ("gradient", F32)), BF16,
    doc="One logit's gradient: bf16(fma(-expf((f32(x) - max) - logsum), sum, hit ? gradient : +0)).", conformance=_TORCH)


def _tile_backward(B, S, x, position, mx, ls, s, g):
    hits = B.call(bind(TopKOneHot, keys=S.width // LANES), position)
    return B.batch(CrossEntropyElementBackward, x, hits, mx, ls, s, g, axes=(0, 0, None, None, None, None))


CrossEntropyTileBackward = CompositeDefinition(
    "CrossEntropyTileBackward", 1, ("width",),
    lambda S: ((("x", _tile(S)), ("position", U32), ("max", F32), ("logsum", F32), ("sum", F32), ("gradient", F32)),
               _tile(S)), _tile_backward,
    doc="A tile's gradient: TopKOneHot of the target's position, then CrossEntropyElementBackward on each logit.",
    conformance=_TORCH, refuse=_refusal)


# --- the rows ------------------------------------------------------------------------------------------------------------------

def _row_type(S) -> Array:
    return Array(_checked(S).width, BF16)


def _tiles(width: int, x: Coll) -> Coll:
    """Row x's 32 tiles in tile order (`tile_columns`), each one strided run."""
    L, run = BF16.leaves, LANES * VECTOR
    return Coll(Array(LANES, Array(width // LANES, BF16)),
                concat([strided_view(x, L * run * w, L * run, L * SPAN, 1, L * width // LANES) for w in range(LANES)]))


def _row(B, S, x, target):
    tiles = _tiles(S.width, x)
    m = B.batch(bind(LogSoftmaxTileMax, width=S.width), tiles, axes=(0,))
    s = B.batch(bind(LogSoftmaxTileSumExp, width=S.width), tiles, m, axes=(0, None))
    return B.call(CrossEntropyRowEnd, m, s, B.call(bind(Gather, rows=S.width, format="bf16"), target, x))


CrossEntropyRow = CompositeDefinition(
    "CrossEntropyRow", 1, ("width",), lambda S: ((("x", _row_type(S)), ("target", U32)), Tuple(F32, F32, F32)), _row,
    doc="A row's forward: LogSoftmaxTileMax and LogSoftmaxTileSumExp on each tile, then CrossEntropyRowEnd on the target's "
        "logit: (max, logsum, the target's log-probability).", conformance=_TORCH, refuse=_refusal)


def _row_backward(B, S, x, target, mx, ls, g):
    width, L, run = S.width, BF16.leaves, LANES * VECTOR
    tg = B.call(bind(CrossEntropyTargets, width=width), target, g)
    d = B.batch(bind(CrossEntropyTileBackward, width=width), _tiles(width, x), tg[0], mx, ls, tg[1], g,
                axes=(0, 0, None, None, None, None))
    return Coll(Array(width, BF16), concat([strided_view(d, L * run * k, L * run, L * width // LANES, 1, L * SPAN)
                                            for k in range(width // SPAN)]))


CrossEntropyRowBackward = CompositeDefinition(
    "CrossEntropyRowBackward", 1, ("width",),
    lambda S: ((("x", _row_type(S)), ("target", U32), ("max", F32), ("logsum", F32), ("gradient", F32)), _row_type(S)),
    _row_backward,
    doc="A row's backward: CrossEntropyTargets, then CrossEntropyTileBackward on each tile, the gradient in column order.",
    conformance=_TORCH, refuse=_refusal)


# --- the reference -------------------------------------------------------------------------------------------------------------

def _reference(B, S, x):
    xf = _widen(B, x, S.format)
    m = xf[0]
    for i in range(1, S.width):
        m = B.call(RP.F32MaxRef, m, xf[i])
    d = B.batch(RP.F32Sub, xf, m, axes=(0, None))
    e = B.batch(RP.F32ExpRn, d, axes=(0,))
    s = _sum(B, [e[i] for i in range(S.width)])
    return _narrow(B, B.batch(RP.F32Sub, d, B.call(RP.F32LogRn, s), axes=(0, None)), S.format)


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

#: aten's reduction enum
_ATEN_REDUCTION = {1: "mean", 2: "sum"}


def launch(operation: str, shape: tuple[int, ...], dtype: str, *, device: str, source_dtype: str | None = None,
           half_to_float: bool = False, reduction: int = 1, weighted: bool = False, ignore_index: int = -100) -> Any:
    """The bound Definition the tracer emits for an aten ``operation`` on ``device`` ("cpu" or "cuda"): ``shape`` its input's
    ([rows, width], or [width] for a CPU row), ``dtype`` its input's ("float32", "bfloat16"), ``source_dtype`` what that f32
    input was widened from (cross-entropy's ``logits.float()``), and the operation's own arguments. On the CPU log-softmax is
    `ReferenceLogSoftmax_v1` a row; on CUDA the loss of bf16 logits widened to f32 is `CrossEntropyRow_v1` a row (its
    ``_log_softmax``, read only at each target), `NllLoss_v1`, `NllLossBackward_v1` and `CrossEntropyRowBackward_v1` a row
    (``_log_softmax_backward_data`` with ``.float()``'s backward). Refuses any other call."""
    f = {"float32": "f32", "bfloat16": "bf16"}.get(dtype)
    width = shape[-1]
    if operation == "aten._log_softmax" and device == "cpu":
        if half_to_float or f is None:
            raise ValueError("ReferenceLogSoftmax: an f32 or bf16 input, half_to_float false")
        return bind(ReferenceLogSoftmax, width=width, format=f)
    if device != "cuda":
        raise ValueError(f"{operation} on {device}: no loss Definition")
    if operation in ("aten._log_softmax", "aten._log_softmax_backward_data"):
        if f != "f32" or source_dtype != "bfloat16" or half_to_float or (r := _width_refusal(width)):
            raise ValueError(f"{operation}: f32 logits widened from bf16, half_to_float false, "
                             f"{r if f == 'f32' and source_dtype == 'bfloat16' and not half_to_float else 'got otherwise'}")
        return bind(CrossEntropyRow if operation == "aten._log_softmax" else CrossEntropyRowBackward, width=width)
    if operation in ("aten.nll_loss_forward", "aten.nll_loss_backward"):
        if weighted or ignore_index >= 0 or reduction not in _ATEN_REDUCTION:
            raise ValueError(f"{operation}: no class weights, a negative ignore_index, mean or sum reduction")
        if operation == "aten.nll_loss_backward":
            return bind(NllLossBackward, reduction=_ATEN_REDUCTION[reduction])
        statics = {"rows": shape[0], "width": width, "reduction": _ATEN_REDUCTION[reduction]}
        if r := _refusal(statics):
            raise ValueError(f"NllLoss: {r}")
        return bind(NllLoss, **statics)
    raise ValueError(f"{operation}: no loss Definition")
