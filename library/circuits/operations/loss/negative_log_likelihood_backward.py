"""The negative log-likelihood loss's backward: the gradient ``nll_loss_backward_reduce_cuda_kernel_2d`` writes at each valid
target.

    NegativeLogLikelihoodBackward_v1{aggregation}     mean: (gradient, total_weight: f32) -> f32;  sum: (gradient: f32) -> f32

``-(gradient / total_weight)`` (div.rn, NaN 0x7FFFFFFF) for "mean", ``-gradient`` for "sum". Scattering it into the row and
log-softmax's backward are `cross_entropy_backward`'s. The numpy reference is `negative_log_likelihood_backward_reference`."""
from __future__ import annotations

from typing import Any

from verity.circuits.defs import bind
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.silicon import fp

from operations.loss.log_softmax import F32, NAN, TORCH, checked
from operations.loss.negative_log_likelihood import ATEN_REDUCTION, aggregation_refusal

__all__ = ["NegativeLogLikelihoodBackward", "launch"]


def _backward(C, S, g, *tw):
    return fp.f32_neg(fp.f32_div(C, g, tw[0], nan_word=NAN) if S.aggregation == "mean" else g)


def _signature(S):
    S = checked(S, aggregation_refusal)
    return (("gradient", F32),) + ((("total_weight", F32),) if S.aggregation == "mean" else ()), F32


NegativeLogLikelihoodBackward = specialized(
    "NegativeLogLikelihoodBackward", 1, ("aggregation",), lambda S: lambda C, *w: _backward(C, S, *w), _signature,
    doc="The loss's gradient at each valid target: -(mean ? gradient / total_weight : gradient).", refuse=aggregation_refusal,
    conformance=TORCH)


def launch(*, device: str, reduction: int = 1, weighted: bool = False, ignore_index: int = -100) -> Any:
    """The bound Definition the tracer emits for ``aten.nll_loss_backward`` on CUDA: aten's ``reduction`` (1 mean, 2 sum), no
    class weights, a negative ``ignore_index``."""
    if device != "cuda" or weighted or ignore_index >= 0 or reduction not in ATEN_REDUCTION:
        raise ValueError("NegativeLogLikelihoodBackward: on CUDA, no class weights, a negative ignore_index, mean or sum reduction")
    return bind(NegativeLogLikelihoodBackward, aggregation=ATEN_REDUCTION[reduction])
