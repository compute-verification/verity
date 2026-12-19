"""`libdevice`'s reference: each routine on arrays of unsigned words, at its statics. A routine the GPU's math library defines
by its instruction sequence is that sequence's word Definition, evaluated; the rest are written here."""
from __future__ import annotations

import math

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.batch import evaluate_batch
from verity.circuits.ops import fp32 as W

from op_circuits.registry.ref_prims import f32_exp_rn_bits, f32_log_rn_bits, f32_tanh_rn_bits
from operations.math.float_reference import _map, _sqrt, is_nan

#: the word Definitions by id, resolved on first use
_WORDS: dict = {}


def _word(id_: str):
    if not _WORDS:
        from op_circuits.registry import catalog

        _WORDS["table"] = catalog.load()[0]
    return _WORDS["table"].resolve(id_)


def _of(id_: str):
    """The word Definition ``id_`` on arrays of words."""
    def run(S, *arrays):
        d = _word(id_)
        t = d if getattr(d, "statics", ()) else bind(d) if hasattr(d, "body") else d
        return np.asarray(evaluate_batch(t, *(np.asarray(a, dtype=np.uint64) for a in arrays), kernel="reference"),
                          dtype=np.uint64)
    return run


def _routine(table: dict):
    return lambda S, *arrays: table[S.routine](S, *arrays)


def _tanh_bf16(x: int) -> int:
    if is_nan(x << 16):
        return W.BF16_NAN_F2FP
    return W.f32_to_bf16_rn_bits(f32_tanh_rn_bits(x << 16), W.BF16_NAN_F2FP)


def _pow_half(S, x):
    out = []
    for u in np.asarray(x, dtype=np.uint64):
        v = float(np.array([u], np.uint64).view(np.float64)[0])
        ok = v > 0 and math.isfinite(v) and v >= 2.0 ** -1022
        out.append((int(np.array([v ** 0.5 if ok else 0.0], np.float64).view(np.uint64)[0]), int(ok)))
    return out


#: each routine at its statics, on word arrays
ROUTINES = {
    "ExpF32": _routine({"correctly_rounded": _map(lambda S, x: f32_exp_rn_bits(x)), "cuda_expf": _of("NvExpf_v1")}),
    "Exp2F32": _routine({"cuda_exp2f": _of("NvExp2f_v1"), "ex2_approx": _of("Ex2Approx_v1"), "polynomial": _of("Ex2Poly3_v1")}),
    "LogF32": _routine({"correctly_rounded": _map(lambda S, a: f32_log_rn_bits(a)), "cuda_logf": _of("NvLogf_v2"),
                        "cuda_logf_no_flush": _of("NvLogf_v4"), "cuda_logf_quiet_nan": _of("NvLogf_v1")}),
    "Log2F32": _routine({"cuda_log2f": _of("NvLog2f_v1"), "special_function": _of("MufuLg2Ftz_v1")}),
    "SpecialFunctionLog2F32": _of("MufuLg2Ftz_v1"),
    "SpecialFunctionLog2MantissaF32": _of("MufuLg2Mantissa_v1"),
    "ReciprocalF32": _routine({"cuda_fdividef": _of("NvFdividefRcp_v1")}),
    "TanhF32": _routine({"correctly_rounded": _map(lambda S, x: f32_tanh_rn_bits(x))}),
    "TanhBfloat16": _routine({"correctly_rounded": _map(lambda S, x: _tanh_bf16(x))}),
    "SigmoidF32": _routine({"cuda_accurate": _of("NvSigmoid_v1"), "tanh_approx": _of("SigmoidMufuTanh_v1")}),
    "ExpDifferenceF32": _routine({"triton": lambda S, x, m: _of("Ex2Approx_v1")(
        S, _map(lambda S, a, b: W.f32_mul_bits(W.f32_sub_bits(a, b), 0x3FB8AA3B) | (0x400000 if is_nan(a) or is_nan(b) else 0))(
            S, x, m))}),
    "SqrtF32ToBf16": _map(lambda S, s: W.f32_to_bf16_rn_bits(_sqrt(s), W.BF16_NAN_F2FP)),
    "PowHalfF64": _routine({"glibc": _pow_half}),
    "Exp2Table": _of("Exp2Lut127_v1"),
}
