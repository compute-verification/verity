"""The correctly rounded f32 functions on a word: RN32 of the exact exp, ln and tanh, by 100-digit decimal arithmetic. A NaN
result is 0x7FC00000."""
from __future__ import annotations

import decimal
from fractions import Fraction
from functools import lru_cache

from verity.circuits.ops.fp32 import F32_NAN, f32_decode, f32_round

__all__ = ["exp_rn", "log_rn", "tanh_rn"]

_CTX = decimal.Context(prec=100, rounding=decimal.ROUND_HALF_EVEN, Emax=10 ** 9, Emin=-(10 ** 9),
                       traps=[decimal.InvalidOperation, decimal.DivisionByZero, decimal.Overflow])
_INF, _ONE = 0x7F800000, 0x3F800000


def _decimal(v: Fraction) -> decimal.Decimal:
    return _CTX.divide(decimal.Decimal(v.numerator), decimal.Decimal(v.denominator))


def _round(d: decimal.Decimal) -> int:
    return f32_round(Fraction(d))


@lru_cache(maxsize=1 << 22)
def exp_rn(u: int) -> int:
    """RN32(exp(x)): +inf from x > 89 (the last finite result is at 0x42B17217), +0 below -105 (exp(-104) < 2^-150)."""
    c, v = f32_decode(u)
    if c == 2:
        return F32_NAN
    if c == 1 or (c == 0 and v > 89):
        return _INF
    if c == -1 or v < -105:
        return 0
    return _round(_CTX.exp(_decimal(v)))


@lru_cache(maxsize=1 << 22)
def log_rn(u: int) -> int:
    """RN32(ln(x)): a NaN and x < 0 (-inf too) 0x7FC00000, a zero -inf, +inf +inf."""
    c, v = f32_decode(u)
    if c == 2 or c == -1 or (c == 0 and v < 0):
        return F32_NAN
    if c == 1:
        return _INF
    if v == 0:
        return 0xFF800000
    return _round(_CTX.ln(_decimal(v)))


@lru_cache(maxsize=1 << 22)
def tanh_rn(u: int) -> int:
    """RN32(tanh(x)) as (e^2x - 1) / (e^2x + 1): a zero keeps its sign, and |x| >= 9.2 is ±1 (1 - tanh(9.2) < 2^-25)."""
    c, v = f32_decode(u)
    if c == 2:
        return F32_NAN
    if c == 0 and v == 0:
        return u & 0x80000000
    if c or abs(v) >= Fraction(46, 5):
        return _ONE | (0x80000000 if c == -1 or (c == 0 and v < 0) else 0)
    e2 = _CTX.exp(_CTX.multiply(decimal.Decimal(2), _decimal(v)))
    return _round(_CTX.divide(_CTX.subtract(e2, decimal.Decimal(1)), _CTX.add(e2, decimal.Decimal(1))))
