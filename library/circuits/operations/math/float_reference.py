"""`float`'s reference: each routine on arrays of unsigned words, at its statics, element by element on Python ints."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from verity.circuits.ops import fp32 as W

from op_circuits.registry.ref_prims import f32_exp_rn_bits, f32_log_rn_bits, f32_tanh_rn_bits

QNAN, GPU_NAN, INF = 0x7FC00000, 0x7FFFFFFF, 0x7F800000
NANS = {"canonical": QNAN, "gpu": GPU_NAN}
f32_decode, f32_round = W.f32_decode, W.f32_round


def _map(f):
    def run(S, *arrays):
        return np.array([f(S, *(int(x) for x in xs)) for xs in zip(*arrays)], dtype=np.uint64)
    return run


def is_nan(u: int) -> bool:
    return u >> 23 & 0xFF == 0xFF and u & 0x7FFFFF != 0


def _nan_as(word: int, r: int) -> int:
    return word if is_nan(r) else r


def _value(u: int) -> float:
    return float(W.f32_of(u))


def _round_down(x: Fraction) -> int:
    """The f32 at or below x."""
    r = f32_round(x)
    c, v = f32_decode(r)
    if c == 1 or (c == 0 and v > x):
        r = r - 1 if r and not r >> 31 else (r + 1 if r >> 31 else 0x80000001)
    return r


def fma_round_down(a: int, b: int, c: int, nan: int) -> int:
    (ca, va), (cb, vb), (cc, vc) = f32_decode(a), f32_decode(b), f32_decode(c)
    if 0 in (ca, cb, cc) and (ca, cb, cc) == (0, 0, 0):
        x = va * vb + vc
        if x == 0:
            return W.f32_fma_bits(a, b, c)
        return _round_down(x)
    return _nan_as(nan, W.f32_fma_bits(a, b, c))


def _key(u: int) -> int:
    return u ^ 0xFFFFFFFF if u >> 31 else u | 0x80000000


def _ordered(u: int) -> int:
    """u's order among non-NaN words, +0 and -0 equal."""
    return 0x80000000 if u & 0x7FFFFFFF == 0 else _key(u)


def _flush(u: int) -> int:
    return u & 0x80000000 if u >> 23 & 0xFF == 0 else u


def _lt_ftz(a: int, b: int) -> int:
    if is_nan(a) or is_nan(b):
        return 0
    return int(_ordered(_flush(a)) < _ordered(_flush(b)))


def _maximum(a: int, b: int) -> int:
    if is_nan(a) or is_nan(b):
        return QNAN
    return b if _ordered(b) > _ordered(a) else a


def _sqrt(x: int) -> int:
    if x == 0x80000000:
        return x
    r = W.bits_of(np.sqrt(np.float32(W.f32_of(x))))
    return QNAN if is_nan(r) else r


def _ceiling_ftz(x: int) -> int:
    e = x >> 23 & 0xFF
    if e == 0xFF:
        return GPU_NAN if x & 0x7FFFFF else x
    if e == 0:
        return x & 0x80000000
    r = W.bits_of(np.float32(math.ceil(_value(x))))
    return 0x80000000 if x >> 31 and r == 0 else r


def _rint(x: int) -> int:
    if is_nan(x):
        return x | 0x400000
    return W.bits_of(np.rint(np.float32(W.f32_of(x))))


def _truncate(x: int, lo: int, hi: int) -> int:
    """x toward zero as an integer in [lo, hi], saturated; a NaN 0."""
    if is_nan(x):
        return 0
    c, v = f32_decode(x)
    t = (hi if c == 1 else lo) if c else int(v)
    return min(hi, max(lo, t))


def _low_byte(x: int) -> int:
    if is_nan(x) or x >> 31:
        return 0
    c, v = f32_decode(x)
    if c == 1 or v >= 1 << 32:
        return 0xFF
    return int(v) & 0xFF if v >= 1 else 0


def _f64_to_u32(x: int) -> int:
    v = float(np.array([x], np.uint64).view(np.float64)[0])
    if math.isnan(v) or x >> 63:
        return 0
    return min((1 << 32) - 1, int(np.rint(v))) if v < 2 ** 33 else (1 << 32) - 1


def _f64(v: float) -> int:
    return int(np.array([v], np.float64).view(np.uint64)[0])


def _mul_wide(a: int, b: int) -> int:
    if is_nan(a) or is_nan(b):
        q = a if is_nan(a) else b
        return (q >> 31) << 63 | 0x7FF8000000000000 | (q & 0x3FFFFF) << 29
    return _f64(float(np.float64(np.float32(W.f32_of(a))) * np.float64(np.float32(W.f32_of(b)))))


def _f64_mul(a: int, b: int) -> int:
    va, vb = (np.array([u], np.uint64).view(np.float64)[0] for u in (a, b))
    r = _f64(float(va * vb))
    if math.isnan(va) or math.isnan(vb):
        return (a if math.isnan(va) else b) | 1 << 51
    return r


def _f16_to_f32(h: int) -> int:
    r = W.bits_of(np.float32(np.array([h], np.uint16).view(np.float16)[0]))
    return GPU_NAN if is_nan(r) else r


def _f32_to_f16(x: int) -> int:
    if is_nan(x):
        return 0x7FFF
    return int(np.array([np.float16(W.f32_of(x))], np.float16).view(np.uint16)[0])


def _narrow_bf16(S, x: int) -> int:
    if S.SATURATE and 0x7F7F8000 <= x & 0x7FFFFFFF <= INF:
        return 0x7F7F | (x >> 31) << 15
    return W.f32_to_bf16_rn_bits(x, W.BF16_NAN_F2FP)


def _e8m0(S, x: int) -> int:
    if S.ROUTINE == "cuda" and x in (0, 0xFF):
        return 0x0040 if x == 0 else 0x7FFF
    return x << 7


def _order_key(x: int) -> int:
    return 0xFFFFFFFF if is_nan(x) else _key(x)


def _from_order_key(k: int) -> int:
    return k & 0x7FFFFFFF if k >> 31 else k ^ 0xFFFFFFFF


def _power_of_two_ceiling(y: int) -> int:
    floor = W.bits_of(np.float32(1e-10))
    m = floor if is_nan(y) else max(y & 0x7FFFFFFF, floor)
    return (m + 0x7FFFFF) & 0xFF800000


def _tanh_bf16(x: int) -> int:
    if is_nan(x << 16):
        return W.BF16_NAN_F2FP
    return W.f32_to_bf16_rn_bits(f32_tanh_rn_bits(x << 16), W.BF16_NAN_F2FP)


def _scale_numerator(a: int, b: int) -> int:
    ab = abs(_value(b))
    if ab > 8.507059173023462e37 or ab < 1.1754943508222875e-38:
        return _nan_as(GPU_NAN, W.f32_mul_bits(a, 0x3E800000 if ab > 1 else 0x4B800000))
    return a


def _nonzero_ftz(x: int) -> bool:
    return x >> 23 & 0xFF != 0 and not is_nan(x)


#: each routine at its statics, on word arrays
ROUTINES = {
    "F32Subtract": _map(lambda S, a, b: _nan_as(NANS[S.NAN], W.f32_sub_bits(a, b))),
    "F32MultiplyAddRoundDown": _map(lambda S, a, b, c: fma_round_down(a, b, c, NANS[S.NAN])),
    "F32AddPositiveZero": _map(lambda S, x: W.F32Add.evaluate(x, 0)),
    "F32MultiplyConstant": _map(lambda S, x: W.F32MulFtz.evaluate(x, S.K) if S.FTZ else _nan_as(QNAN, W.f32_mul_bits(x, S.K))),
    "F32MultiplyToF64": _map(lambda S, a, b: _mul_wide(a, b)),
    "F64Multiply": _map(lambda S, a, b: _f64_mul(a, b)),
    "DivisionNumeratorScale": _map(lambda S, a, b: _scale_numerator(a, b)),
    "F32GreaterThan": _map(lambda S, a, b: int(_value(a) > _value(b))),
    "F32GreaterOrEqualUnordered": _map(lambda S, a, b: int(not _value(b) > _value(a))),
    "F32LessThanFlushToZero": _map(lambda S, a, b: _lt_ftz(a, b)),
    "F32CompareZeroFlushToZero": _map(lambda S, x: int(_nonzero_ftz(x) and (S.COMPARISON == "not_equal" or not x >> 31))),
    "F32Maximum": _map(lambda S, a, b: _maximum(a, b)),
    "F32SquareRoot": _map(lambda S, x: _sqrt(x)),
    "F32CeilingFlushToZero": _map(lambda S, x: _ceiling_ftz(x)),
    "F32RoundToInteger": _map(lambda S, x: _rint(x)),
    "F32Exponential": _map(lambda S, x: f32_exp_rn_bits(x)),
    "F32Logarithm": _map(lambda S, x: f32_log_rn_bits(x)),
    "F32HyperbolicTangent": _map(lambda S, x: f32_tanh_rn_bits(x)),
    "Bf16HyperbolicTangent": _map(lambda S, x: _tanh_bf16(x)),
    "F32ToS8Truncate": _map(lambda S, x: _truncate(x, -128, 127) & 0xFF),
    "F32ToI64Truncate": _map(lambda S, x: _truncate(x, -(1 << 63), (1 << 63) - 1) & (1 << 64) - 1),
    "F32ToU32TruncateLowByte": _map(lambda S, x: _low_byte(x)),
    "F64ToU32RoundSaturate": _map(lambda S, x: _f64_to_u32(x)),
    "F16WidenToF32": _map(lambda S, h: _f16_to_f32(h)),
    "F32NarrowToF16": _map(lambda S, x: _f32_to_f16(x)),
    "F32NarrowToBf16": _map(_narrow_bf16),
    "E8m0WidenToBf16": _map(_e8m0),
    "F32ToOrderKey": _map(lambda S, x: _order_key(x)),
    "F32FromOrderKey": _map(lambda S, k: _from_order_key(k)),
    "PowerOfTwoCeiling": _map(lambda S, y: _power_of_two_ceiling(y)),
    "PowerOfTwoCeilingExponent": _map(lambda S, s: (s + 0x7FFFFF) >> 23 & 0xFF),
    "Bf16IsNotANumber": _map(lambda S, x: int(is_nan(x << 16))),
}
