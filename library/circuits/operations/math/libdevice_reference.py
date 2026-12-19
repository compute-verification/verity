"""`libdevice`'s reference: each routine on arrays of unsigned words, at its statics."""
from __future__ import annotations

import math

import numpy as np
from verity.circuits.ops import fp32 as W

from operations.math import libdevice_words as LW
from operations.math.correctly_rounded import exp_rn, log_rn, tanh_rn
from operations.math.exp import exp2_table_words
from operations.math.float_reference import _map, _sqrt, is_nan


def _of(f):
    """The word function ``f`` on arrays of words."""
    return _map(lambda S, *x: f(*x))


def _routine(table: dict):
    return lambda S, *arrays: table[S.routine](S, *arrays)


def _tanh_bf16(x: int) -> int:
    if is_nan(x << 16):
        return W.BF16_NAN_F2FP
    return W.f32_to_bf16_rn_bits(tanh_rn(x << 16), W.BF16_NAN_F2FP)


def _exp_difference(x: int, m: int) -> int:
    d = W.f32_mul_bits(W.f32_sub_bits(x, m), 0x3FB8AA3B) | (0x400000 if is_nan(x) or is_nan(m) else 0)
    return LW.ex2_approx(d)


def _pow_half(S, x):
    out = []
    for u in np.asarray(x, dtype=np.uint64):
        v = float(np.array([u], np.uint64).view(np.float64)[0])
        ok = v > 0 and math.isfinite(v) and v >= 2.0 ** -1022
        out.append((int(np.array([v ** 0.5 if ok else 0.0], np.float64).view(np.uint64)[0]), int(ok)))
    return out


#: each routine at its statics, on word arrays
ROUTINES = {
    "ExpF32": _routine({"correctly_rounded": _of(exp_rn), "cuda_expf": _of(LW.nv_expf)}),
    "Exp2F32": _routine({"cuda_exp2f": _of(LW.nv_exp2f), "ex2_approx": _of(LW.ex2_approx), "polynomial": _of(LW.exp2_polynomial)}),
    "LogF32": _routine({"correctly_rounded": _of(log_rn), "cuda_logf": _of(LW.nv_logf_gpu),
                        "cuda_logf_no_flush": _of(lambda a: LW.nv_logf_gpu(a, ftz=False)), "cuda_logf_quiet_nan": _of(LW.nv_logf)}),
    "Log2F32": _routine({"cuda_log2f": _of(LW.nv_log2f), "special_function": _of(LW.mufu_lg2)}),
    "SpecialFunctionLog2F32": _of(LW.mufu_lg2),
    "SpecialFunctionLog2MantissaF32": _of(LW.mufu_lg2_mantissa),
    "ReciprocalF32": _routine({"cuda_fdividef": _of(LW.fdividef_reciprocal)}),
    "TanhF32": _routine({"correctly_rounded": _of(tanh_rn)}),
    "TanhBf16": _routine({"correctly_rounded": _of(_tanh_bf16)}),
    "SigmoidF32": _routine({"cuda_accurate": _of(LW.sigmoid_accurate), "tanh_approx": _of(LW.sigmoid_tanh_approx)}),
    "ExpDifferenceF32": _routine({"triton": _of(_exp_difference)}),
    "SqrtF32ToBf16": _map(lambda S, s: W.f32_to_bf16_rn_bits(_sqrt(s), W.BF16_NAN_F2FP)),
    "PowHalfF64": _routine({"glibc": _pow_half}),
    "Exp2Table": _of(lambda t: exp2_table_words()[2 * t] | exp2_table_words()[2 * t + 1] << 16),
}
