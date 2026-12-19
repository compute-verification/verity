"""`libdevice`'s reference: each routine on arrays of unsigned words, at its statics. A routine the GPU's math library defines
by its instruction sequence is that sequence's word Definition, evaluated; the rest are written here."""
from __future__ import annotations

import math

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.batch import evaluate_batch
from verity.circuits.ops import fp32 as W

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


def _log(S, a):
    return _of({(True, "gpu"): "NvLogf_v2", (False, "gpu"): "NvLogf_v4", (True, "quiet"): "NvLogf_v1"}[(S.FTZ, S.NAN)])(S, a)


def _pow_half(S, x):
    out = []
    for u in np.asarray(x, dtype=np.uint64):
        v = float(np.array([u], np.uint64).view(np.float64)[0])
        ok = v > 0 and math.isfinite(v) and v >= 2.0 ** -1022
        out.append((int(np.array([v ** 0.5 if ok else 0.0], np.float64).view(np.uint64)[0]), int(ok)))
    return out


#: each routine at its statics, on word arrays
ROUTINES = {
    "LibdeviceExp": _of("NvExpf_v1"),
    "Exp2Approximate": _of("Ex2Approx_v1"),
    "LibdeviceExp2": _of("NvExp2f_v1"),
    "LibdeviceLog2": _of("NvLog2f_v1"),
    "LibdeviceFastDivideReciprocal": _of("NvFdividefRcp_v1"),
    "LibdeviceLog": _log,
    "Log2ApproximateFlushToZero": _of("MufuLg2Ftz_v1"),
    "Log2ApproximateMantissa": _of("MufuLg2Mantissa_v1"),
    "Exp2Table": _of("Exp2Lut127_v1"),
    "F32SquareRootToBf16": _map(lambda S, s: W.f32_to_bf16_rn_bits(_sqrt(s), W.BF16_NAN_F2FP)),
    "ExpOfDifferenceApproximate": lambda S, x, m: _of("Ex2Approx_v1")(
        S, _map(lambda S, a, b: W.f32_mul_bits(W.f32_sub_bits(a, b), 0x3FB8AA3B) | (0x400000 if is_nan(a) or is_nan(b) else 0))(
            S, x, m)),
    "F64PowerHalf": _pow_half,
    "Sigmoid": lambda S, x: _of({"accurate": "NvSigmoid_v1", "tanh_approximate": "SigmoidMufuTanh_v1"}[S.ROUTINE])(S, x),
    "Exp2Polynomial": _of("Ex2Poly3_v1"),
}
