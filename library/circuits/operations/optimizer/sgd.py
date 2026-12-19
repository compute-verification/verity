"""SGD's update on f32 parameters, as torch's CUDA foreach kernel computes it; every NaN result is the GPU's
0x7FFFFFFF.

    SgdStep_v1{width, contraction}  (parameter, gradient: width f32, alpha: f32) -> width f32
    SgdStepScalar_v1                (learning_rate: f64) -> (f32, bit)

``torch.optim.SGD(foreach=True)`` at momentum 0 and weight decay 0, ``_foreach_add_(params, grads, alpha=-lr)``:
``p + alpha * g``, ``alpha = f32(-lr)`` (`SgdStepScalar_v1`, its bit SGD's ``not lr < 0.0`` and the cast not refused);
``contraction`` "fma" is one FFMA, "mul_add" ``RN(p + RN(alpha * g))``. The reference is `sgd_reference`.
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR
from verity.circuits.boolean.trace import definition
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import host_f64 as H
from operations.optimizer.adamw import STEP_WIDTH, check_contraction, check_width

__all__ = ["SgdStep", "SgdStepScalar", "launch"]

BIT = BL.BIT
F32 = Array(32, BIT)
F64 = Array(64, BIT)
NAN = fp.F32_NAN_PTX


def sgd_element(C, p, g, alpha, contraction: str):
    if contraction == "fma":
        return fp.f32_fma(C, alpha, g, p, nan_word=NAN)
    return fp.f32_add(C, p, fp.f32_mul(C, alpha, g, nan_word=NAN), nan_word=NAN)


def _sgd_build(S: Any):
    n, contraction = check_width(S), check_contraction(S)
    return lambda C, *e: [sgd_element(C, p, g, e[2 * n], contraction) for p, g in zip(e[:n], e[n:2 * n], strict=True)]


def _sgd_signature(S: Any):
    check_contraction(S)
    row = Array(check_width(S), F32)
    return (("parameter", row), ("gradient", row), ("alpha", F32)), row


SgdStep = specialized(
    "SgdStep", 1, ("width", "contraction"), _sgd_build, _sgd_signature,
    doc="SGD(foreach=True)'s step of width f32 elements at momentum and weight decay 0: p + alpha g, fma(alpha, g, p) at "
        "contraction 'fma', RN(p + RN(alpha g)) at 'mul_add'")


def sgd_scalar(C, lr):
    """``(f32(-lr), ok)``: ``ok`` is SGD's ``not lr < 0.0`` and the cast not refused."""
    X = H.unpack(C, lr)
    alpha, refused = H.f64_to_f32(C, H.f64_neg(lr))
    return alpha, C.AND(NOT(C.AND(X.s, NOT(OR(C, X.zero, X.nan)))), NOT(refused))


SgdStepScalar = definition(
    "SgdStepScalar", 1, lambda C, lr: (lambda r: [r[0], [r[1]]])(sgd_scalar(C, lr)), (("learning_rate", F64),),
    Tuple(F32, BIT), doc="SGD's alpha Scalar::to<float>(-lr); ok = not lr < 0 and the cast not refused")


def launch(widths: tuple[int, ...], *, dtype: str, device: str = "cuda", foreach: bool | None = True, fused: bool | None = None,
           momentum: float = 0.0, weight_decay: float = 0.0, nesterov: bool = False, maximize: bool = False,
           ) -> list[tuple[Any, dict]]:
    """The Definitions and statics of one traced ``torch.optim.SGD`` step, in the order it calls them: ``widths`` the numel
    of each parameter's tensor, ``dtype`` their dtype, the rest the optimizer's settings. A step these Definitions are not
    refuses (``ValueError``) naming what differs."""
    if device != "cuda" or not foreach or fused:
        raise ValueError(f"SGD on {device!r}, foreach={foreach}, fused={fused}: these are torch's CUDA foreach kernels")
    if momentum or weight_decay or nesterov or maximize:
        raise ValueError(f"SGD with momentum {momentum}, weight decay {weight_decay}, nesterov {nesterov}, maximize "
                         f"{maximize}: the step is plain SGD")
    if dtype != "float32":
        raise ValueError(f"SGD on {dtype} parameters: the step is f32's")
    if bad := [n for n in widths if n % STEP_WIDTH]:
        raise ValueError(f"SGD: tensors of {bad} elements are no multiple of {STEP_WIDTH}, one block's run")
    # nvcc contracts by default (-fmad=true): p + alpha * g is one FFMA
    return [(SgdStepScalar, {}), (SgdStep, dict(width=STEP_WIDTH, contraction="fma"))]
