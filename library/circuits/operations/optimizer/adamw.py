"""AdamW's update on f32 optimizer state, as torch's CUDA foreach kernels compute it; every f32 NaN result is the GPU's
0x7FFFFFFF and every rounding to bf16 F2FP's (NaN 0x7FFF); nothing is flushed.

    AdamWStep_v1{width, contraction, copy}  (parameter, gradient, first_moment, second_moment: width f32, scalars: 7 f32)
                                            -> (width f32, width f32, width f32[, width bf16])
    AdamWStepScalars_v1                     (learning_rate, beta1, beta2, eps, weight_decay: f64, step: f32)
                                            -> (7 f32, f32, bit)

``torch.optim.AdamW(foreach=True)``'s step (not capturable, fused, amsgrad or maximize) on one run of ``width``
elements of one tensor, each line one foreach kernel:

1. ``p1 = RN(p * a)``                                       ``_foreach_mul_(params, 1 - lr * weight_decay)``
2. ``m1 = lerp(m, g, w)``, ``d = RN(g - m)``:               ``_foreach_lerp_(exp_avgs, grads, 1 - beta1)``
   ``|w| < 0.5 ? m + w * d : g - d * RN(1 - w)``
3. ``v1 = RN(v * b2)``                                      ``_foreach_mul_(exp_avg_sqs, beta2)``
4. ``v2 = c2 == 1 ? fma(g, g, v1) : fma(c2, RN(g * g), v1)``  ``_foreach_addcmul_(exp_avg_sqs, grads, grads, 1 - beta2)``
5. ``dd = RN(RN(sqrt.rn(v2) / s2) + e)``                    ``_foreach_sqrt``, ``_foreach_div_``, ``_foreach_add_(.., eps)``
6. ``p2 = fma(st, RN(m1 / dd), p1)``                        ``_foreach_addcdiv_(params, exp_avgs, denom, step_size)``

-> (p2, m1, v2), with ``copy`` "bf16" also ``bf16_rn(p2)`` (``param.copy_(master)``). ``contraction`` is step 2's, the one
nvcc chooses: "fma" reads its branches as ``fma(w, d, m)`` and ``fma(-d, RN(1 - w), g)``, "mul_add" as ``RN(m + RN(w * d))``
and ``RN(g - RN(d * RN(1 - w)))``. Steps 4 and 6 are explicit ``std::fma``. Step 1 always multiplies: at weight decay 0
the scalars give a = 1.0, and ``RN(p * 1) = p`` but for a NaN, which step 6 makes 0x7FFFFFFF either way.

``scalars`` is (a, w, b2, c2, s2, e, st) = (f32(1 - lr * weight_decay), f32(1 - beta1), f32(beta2), f32(1 - beta2),
f32((1 - beta2 ** t) ** 0.5), f32(eps), f32((lr / (1 - beta1 ** t)) * -1)), the kernels' ``Scalar::to<float>()`` of the host's
Python floats, which `AdamWStepScalars_v1` computes once a step in CPython's f64 arithmetic (glibc's ``pow``): t = RN(step + 1)
in f32, ``1 - beta ** t`` for each beta (`AdamWStepScalarsBiasCorrection_v1`), ``bc2 ** 0.5`` (`PowHalfF64_v1`), and the seven
words (`AdamWStepScalarsWords_v1`); its bit is the conjunction of what would make torch or CPython raise instead.
The reference is `adamw_reference`.
"""
from __future__ import annotations

from typing import Any

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean.elementwise import specialized
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn
from verity.circuits.refs import tuple_of
from verity.circuits.silicon import fp
from verity.circuits.types import Array, Tuple

from op_circuits.registry import host_f64 as H
from operations.math.libdevice import PowHalfF64

__all__ = ["AdamWStep", "AdamWStepScalars", "AdamWStepScalarsBiasCorrection", "AdamWStepScalarsWords", "CONTRACTIONS",
           "SCALARS", "STEP_WIDTH", "check_contraction", "check_width", "launch"]

BIT = BL.BIT
F32 = Array(32, BIT)
F64 = Array(64, BIT)
BF16 = Array(16, BIT)
NAN = fp.F32_NAN_PTX
BF16_NAN = W.BF16_NAN_F2FP
F32_ONE = 0x3F800000
HALF = 0x3F000000
#: the order of `AdamWStep_v1`'s scalars
SCALARS = ("a", "w", "b2", "c2", "s2", "e", "st")
CONTRACTIONS = ("fma", "mul_add")
COPIES = (None, "bf16")
WIDTH_MAX = 1 << 31
#: the elements of one step block: a run of one tensor
STEP_WIDTH = 64


# --- the step --------------------------------------------------------------------------------------------------------------

def _eq(C, x, value: int):
    return and_reduce(C, [b if (value >> i) & 1 else NOT(b) for i, b in enumerate(x)])


def lerp(C, m, g, w, contraction: str):
    """Lerp.h's ``lerp(m, g, w)`` in f32: ``|w| < 0.5 ? m + w (g - m) : g - (g - m)(1 - w)``."""
    d = fp.f32_sub(C, g, m, nan_word=NAN)
    _, small = sub(C, list(w[:31]), const_bits(HALF, 31), 31)
    om = fp.f32_sub(C, fp.f32_const(F32_ONE), w, nan_word=NAN)
    if contraction == "fma":
        # one FFMA either way, its operands chosen by the branch: (w, d, m) or (-d, 1 - w, g)
        x = mux(C, small, list(w), fp.f32_neg(d))
        y = mux(C, small, d, om)
        z = mux(C, small, list(m), list(g))
        return fp.f32_fma(C, x, y, z, nan_word=NAN)
    lo = fp.f32_add(C, m, fp.f32_mul(C, w, d, nan_word=NAN), nan_word=NAN)
    hi = fp.f32_sub(C, g, fp.f32_mul(C, d, om, nan_word=NAN), nan_word=NAN)
    return mux(C, small, lo, hi)


def adamw_element(C, p, g, m, v, k, contraction: str):
    """One element's (p2, m1, v2), k the scalars in `SCALARS` order."""
    a, w, b2, c2, s2, e, st = k
    p1 = fp.f32_mul(C, p, a, nan_word=NAN)
    m1 = lerp(C, m, g, w, contraction)
    v1 = fp.f32_mul(C, v, b2, nan_word=NAN)
    one = _eq(C, c2, F32_ONE)
    gg = fp.f32_mul(C, g, g, nan_word=NAN)
    v2 = fp.f32_fma(C, mux(C, one, list(g), list(c2)), mux(C, one, list(g), gg), v1, nan_word=NAN)
    r = fp.f32_div(C, f32_sqrt_rn(C, v2), s2, nan_word=NAN)
    dd = fp.f32_add(C, r, e, nan_word=NAN)
    q = fp.f32_div(C, m1, dd, nan_word=NAN)
    p2 = fp.f32_fma(C, st, q, p1, nan_word=NAN)
    return p2, m1, v2


def check_width(S: Any) -> int:
    v = S.width
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= WIDTH_MAX:
        raise ValueError(f"width = {v!r} is outside 1..{WIDTH_MAX}")
    return v


def check_contraction(S: Any) -> str:
    if S.contraction not in CONTRACTIONS:
        raise ValueError(f"contraction is one of {CONTRACTIONS}, not {S.contraction!r}")
    return S.contraction


def _adamw_build(S: Any):
    n, contraction, copy = check_width(S), check_contraction(S), S.copy

    def build(C, *e):
        p, g, m, v, k = e[:n], e[n:2 * n], e[2 * n:3 * n], e[3 * n:4 * n], e[4 * n:]
        outs = [adamw_element(C, *row, k, contraction) for row in zip(p, g, m, v, strict=True)]
        res = [o[0] for o in outs] + [o[1] for o in outs] + [o[2] for o in outs]
        if copy == "bf16":
            res += [fp.f32_to_bf16(C, o[0], BF16_NAN) for o in outs]
        return res
    return build


def _adamw_signature(S: Any):
    n = check_width(S)
    check_contraction(S)
    if S.copy not in COPIES:
        raise ValueError(f"copy is one of {COPIES}, not {S.copy!r}")
    row = Array(n, F32)
    outs = (row, row, row) + ((Array(n, BF16),) if S.copy == "bf16" else ())
    return ((("parameter", row), ("gradient", row), ("first_moment", row), ("second_moment", row),
             ("scalars", Array(len(SCALARS), F32))), Tuple(*outs))


AdamWStep = specialized(
    "AdamWStep", 1, ("width", "contraction", "copy"), _adamw_build, _adamw_signature,
    doc="AdamW(foreach=True)'s step of width f32 elements: p1 = RN(p a); m1 = lerp(m, g, w), contracted as contraction says; "
        "v2 = fma(c2, RN(g g), RN(v b2)), fma(g, g, ..) at c2 = 1; p2 = fma(st, RN(m1 / RN(RN(sqrt.rn(v2) / s2) + e)), p1) "
        "-> (p2, m1, v2[, bf16_rn(p2) with copy 'bf16'])")


# --- the step's host scalars ------------------------------------------------------------------------------------------------

def _nonneg(C, x):
    """Python's ``0.0 <= x`` for an f64 word."""
    X = H.unpack(C, x)
    return C.AND(NOT(X.nan), OR(C, NOT(X.s), X.zero))


def _beta_ok(C, b):
    """AdamW's ``0.0 <= beta < 1.0``."""
    return C.AND(H.u_less(C, b[:63], H.F64_ONE), OR(C, NOT(b[63]), H.unpack(C, b).zero))


def _whole(C, t):
    """The f32 word t is a finite integer of at least 1."""
    e = t[23:31]
    amt, below = sub(C, e, const_bits(127, 8), 8)
    frac = fp.shl(C, list(t[:23]), amt)
    return and_reduce(C, [NOT(t[31]), NOT(below), NOT(and_reduce(C, e)), NOT(or_reduce(C, frac))])


def _one_minus_pow(C, beta, y):
    """``1 - beta ** y`` for 0 <= beta < 1 and y >= 1: 1 at beta zero or subnormal and where glibc's main path finds the power
    below e^-512."""
    p, big = H.pow_main(C, beta, y)
    one = OR(C, NOT(H.unpack(C, beta).e_nz), big)
    return mux(C, one, H.c64(H.F64_ONE), H.f64_sub(C, H.c64(H.F64_ONE), p))


def bias_corrections(C, b1, b2, step):
    """``(bc1, bc2, t, ok)``: t = RN(step + 1), ``1 - beta ** float(t)`` for each beta, ``ok`` both betas in [0, 1) and t a
    finite integer of at least 1."""
    t = fp.f32_add(C, step, fp.f32_const(F32_ONE))
    y = H.f32_to_f64(C, t)
    ok = and_reduce(C, [_beta_ok(C, b1), _beta_ok(C, b2), _whole(C, t)])
    return _one_minus_pow(C, b1, y), _one_minus_pow(C, b2, y), t, ok


def scalar_words(C, lr, b1, b2, eps, wd, bc1, s2, ok1, ok2):
    """``(k, ok)``: the seven f32 words in `SCALARS` order, and ``ok1 & ok2`` with AdamW's ``0 <= lr, eps, weight_decay``,
    ``bc1 != 0`` and no cast past FLT_MAX (``c10::checked_convert``)."""
    one = H.c64(H.F64_ONE)
    wd0 = H.unpack(C, wd).zero
    vals = [H.f64_sub(C, one, H.f64_mul(C, lr, wd)), H.f64_sub(C, one, b1), b2, H.f64_sub(C, one, b2), s2, eps,
            H.f64_neg(H.f64_div(C, lr, bc1))]
    words, refused = zip(*(H.f64_to_f32(C, v) for v in vals))
    k = [mux(C, wd0, fp.f32_const(F32_ONE), words[0])] + list(words[1:])
    refused = [C.AND(NOT(wd0), refused[0])] + list(refused[1:])
    ok = and_reduce(C, [ok1, ok2, _nonneg(C, lr), _nonneg(C, eps), _nonneg(C, wd), NOT(H.unpack(C, bc1).zero)]
                    + [NOT(r) for r in refused])
    return k, ok


K = Array(len(SCALARS), F32)


AdamWStepScalarsBiasCorrection = definition(
    "AdamWStepScalarsBiasCorrection", 1,
    lambda C, b1, b2, step: (lambda r: [r[0], r[1], r[2], [r[3]]])(bias_corrections(C, b1, b2, step)),
    (("beta1", F64), ("beta2", F64), ("step", F32)), Tuple(F64, F64, F32, BIT),
    doc="t = RN(step + 1) (f32) and (1 - beta1 ** t, 1 - beta2 ** t) with CPython's ** (glibc pow, FMA variant); ok = "
        "0 <= betas < 1 and t a finite integer >= 1")


AdamWStepScalarsWords = definition(
    "AdamWStepScalarsWords", 1,
    lambda C, lr, b1, b2, eps, wd, bc1, s2, ok1, ok2: (lambda r: [*r[0], [r[1]]])(
        scalar_words(C, lr, b1, b2, eps, wd, bc1, s2, ok1[0], ok2[0])),
    (("learning_rate", F64), ("beta1", F64), ("beta2", F64), ("eps", F64), ("weight_decay", F64), ("bias_correction1", F64),
     ("bias_correction2_root", F64), ("bias_ok", BIT), ("root_ok", BIT)), Tuple(K, BIT),
    doc="Scalar::to<float> of (1 - lr wd, or 1.0 at wd = 0; 1 - beta1; beta2; 1 - beta2; the root; eps; (lr / bc1) * -1); "
        "ok = both oks, 0 <= lr, eps, wd, bc1 != 0 and no cast refused")


def _scalars_signature(S: Any):
    return ((("learning_rate", F64), ("beta1", F64), ("beta2", F64), ("eps", F64), ("weight_decay", F64), ("step", F32)),
            Tuple(K, F32, BIT))


def _scalars(B, S, lr, beta1, beta2, eps, wd, step):
    """`AdamWStepScalarsBiasCorrection_v1`, `PowHalfF64_v1` of bc2, `AdamWStepScalarsWords_v1` -> (the scalars, the
    incremented step, ok)."""
    bc = B.call(AdamWStepScalarsBiasCorrection, beta1, beta2, step)
    s2 = B.call(bind(PowHalfF64, routine="glibc"), bc[1])
    out = B.call(AdamWStepScalarsWords, lr, beta1, beta2, eps, wd, bc[0], s2[0], bc[3], s2[1])
    return tuple_of(out[0], bc[2], out[1])


AdamWStepScalars = CompositeDefinition("AdamWStepScalars", 1, (), _scalars_signature, _scalars, doc=_scalars.__doc__,
                                       conformance="exact-model-tested")


# --- the launch rule -------------------------------------------------------------------------------------------------------

def launch(widths: tuple[int, ...], *, dtype: str, device: str = "cuda", foreach: bool | None = True, fused: bool | None = None,
           capturable: bool = False, amsgrad: bool = False, maximize: bool = False, differentiable: bool = False,
           copy_dtype: str | None = None) -> list[tuple[Any, dict]]:
    """The Definitions and statics of one traced ``torch.optim.AdamW`` step, in the order it calls them: ``widths`` the numel
    of each parameter's tensor, ``dtype`` its state's dtype, ``copy_dtype`` the dtype of a parameter the result is copied
    into (``param.copy_(master)``), the rest the optimizer's flags. A step these Definitions are not refuses (``ValueError``)
    naming what differs."""
    if device != "cuda" or not foreach or fused:
        raise ValueError(f"AdamW on {device!r}, foreach={foreach}, fused={fused}: these are torch's CUDA foreach kernels")
    flags = dict(capturable=capturable, amsgrad=amsgrad, maximize=maximize, differentiable=differentiable)
    if on := [k for k, v in flags.items() if v]:
        raise ValueError(f"AdamW with {', '.join(on)}: not this step")
    if dtype != "float32":
        raise ValueError(f"AdamW on {dtype} state: the step is f32's")
    if bad := [n for n in widths if n % STEP_WIDTH]:
        raise ValueError(f"AdamW: tensors of {bad} elements are no multiple of {STEP_WIDTH}, one block's run")
    if copy_dtype not in (None, "bfloat16"):
        raise ValueError(f"AdamW copied into a {copy_dtype} parameter: the copy is bf16's")
    # nvcc contracts by default (-fmad=true): the lerp's multiply-adds are FFMAs
    statics = dict(width=STEP_WIDTH, contraction="fma", copy="bf16" if copy_dtype == "bfloat16" else None)
    return [(AdamWStepScalars, {}), (AdamWStep, statics)]
