"""The negative log-likelihood loss over rows, as torch's CUDA kernel ``nll_loss_forward_reduce_cuda_kernel_2d`` computes it.

    NegativeLogLikelihood_v1{rows, width, aggregation}    (log_probability: rows f32, target: rows u32) -> (loss, total_weight: f32)

A target is valid when below ``width`` unsigned (torch's ``ignore_index`` -100 is not). T = clamp(2^round(log2(rows // 16)),
32, 1024) threads (`nll_threads`): thread t subtracts the log-probability of each valid row t, t + T, ...; a stride tree
(T/2 .. 1) sums them; ``aggregation`` "mean" gives ``sum / total_weight``, "sum" gives ``sum``. total_weight counts the valid
targets: each partial count is an integer below 2^24, where f32 addition is exact, so it is the count converted once. Every
f32 NaN is 0x7FFFFFFF. The numpy reference is `negative_log_likelihood_reference`."""
from __future__ import annotations

import math
from typing import Any

from verity.circuits.boolean.forms import ZERO, const_bits, mux
from verity.circuits.defs import bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from operations.loss.log_softmax import (
    F32,
    NAN,
    TORCH,
    U32,
    add,
    checked,
    width_refusal,
)
from operations.select.topk import popcount

__all__ = ["AGGREGATIONS", "NegativeLogLikelihood", "launch", "nll_threads", "aggregation_refusal"]

ROWS = (16, 1 << 24)
AGGREGATIONS = ("mean", "sum")
#: aten's reduction enum
ATEN_REDUCTION = {1: "mean", 2: "sum"}


def aggregation_refusal(b: dict) -> str | None:
    if b.get("aggregation") is not None and b["aggregation"] not in AGGREGATIONS:
        return f"aggregation = {b['aggregation']!r}: one of {AGGREGATIONS}"
    return None


def _refusal(b: dict) -> str | None:
    r = b.get("rows")
    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or not ROWS[0] <= r <= ROWS[1]):
        return f"rows = {r!r}: from {ROWS[0]} to {ROWS[1]}, the reduce kernel's"
    if b.get("width") is not None and (isinstance(b["width"], bool) or not isinstance(b["width"], int) or b["width"] < 1):
        return f"width = {b['width']!r}: at least 1"
    return aggregation_refusal(b)


def nll_threads(rows: int) -> int:
    """``nll_loss_threads(rows)``: clamp(2^round(log2(rows // 16)), 32, 1024), ``std::round`` taking halves away from zero."""
    return min(max(1 << math.floor(math.log2(rows // 16) + 0.5), 32), 1024)


def _nll(C, S, *w):
    lp, t = w[:S.rows], w[S.rows:]
    T = nll_threads(S.rows)
    valid = [gt_u(C, const_bits(S.width, 32), x) for x in t]
    sh = [fp.f32_const(0)] * T
    for i in range(S.rows):
        sh[i % T] = mux(C, valid[i], add(C, sh[i % T], fp.f32_neg(lp[i])), sh[i % T])
    stride = T // 2
    while stride:
        sh = [add(C, sh[i], sh[i + stride]) for i in range(stride)] + sh[2 * stride:]
        stride //= 2
    n = popcount(C, valid)
    tw = fp.s32_to_f32(C, list(n) + [ZERO] * (32 - len(n)))
    return [fp.f32_div(C, sh[0], tw, nan_word=NAN) if S.aggregation == "mean" else sh[0], tw]


def _signature(S):
    S = checked(S, _refusal)
    return (("log_probability", Array(S.rows, F32)), ("target", Array(S.rows, U32))), Tuple(F32, F32)


NegativeLogLikelihood = specialized(
    "NegativeLogLikelihood", 1, ("rows", "width", "aggregation"), lambda S: lambda C, *w: _nll(C, S, *w), _signature,
    doc="The loss over rows: each thread's sum - log_probability over its valid rows, the stride tree, then (mean ? sum / "
        "total_weight : sum, total_weight), total_weight the count of valid targets.", refuse=_refusal, conformance=TORCH)


def launch(shape: tuple[int, ...], *, device: str, reduction: int = 1, weighted: bool = False,
           ignore_index: int = -100) -> Any:
    """The bound Definition the tracer emits for ``aten.nll_loss_forward`` on CUDA over log-probabilities of ``shape``
    [rows, width] (cross-entropy's, `cross_entropy.launch`), aten's ``reduction`` (1 mean, 2 sum), no class weights, and a
    negative ``ignore_index`` (any target not below width is ignored)."""
    if device != "cuda" or weighted or ignore_index >= 0 or reduction not in ATEN_REDUCTION or width_refusal(shape[-1]):
        raise ValueError("NegativeLogLikelihood: on CUDA, no class weights, a negative ignore_index, mean or sum reduction, the width "
                         "cross-entropy's kernel runs at")
    statics = {"rows": shape[0], "width": shape[-1], "aggregation": ATEN_REDUCTION[reduction]}
    if r := _refusal(statics):
        raise ValueError(f"NegativeLogLikelihood: {r}")
    return bind(NegativeLogLikelihood, **statics)
