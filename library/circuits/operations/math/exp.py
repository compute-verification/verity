"""exp and exp2 on bits: exp(x) correctly rounded, libdevice's expf around its MUFU.EX2, ex2.approx.f32, and Triton's exp of
a difference.

`exp_rn` computes exp(x) = 2^n 2^f to within 2^-55 relative and rounds that once, nearest even, subnormal results included.
No binary32 x whose exp(x) rounds to a finite nonzero word has exp(x) within 2^-29 ulp (so 2^-53 relative) of a rounding
boundary, so the one rounding is exp(x)'s correct rounding.

- t = x log2(e) in fixed point, F = 57 fraction bits: the 24-bit significand times log2(e) at K = 64 bits (a constant, so
  its rows are the significand's shifts, by the digits of its non-adjacent form), shifted right by 133 - e. For x < 0 the
  bits are complemented, -|t| - 2^-F. So |t' - t| < 3 2^-F + 104 2^-(K+1).
- n = floor(t'), f = t' - n = a 2^-8 + b 2^-16 + c 2^-24 + d (d < 2^-24), and 2^f = A(a) (1 + B(b)) (1 + G(c)) (1 + D(d)):
  A(a) = 2^(a/256), B(b) = 2^(b 2^-16) - 1 and G(c) = 2^(c 2^-24) - 1 tables at W = 60 fraction bits (floor), each bit the
  XOR of the monomials of its index's algebraic normal form (2^8 - 9 ANDs an index), and D(d) = d ln2 + (d_hi ln2)^2 / 2
  (d_hi d's top 12 bits; the cube is below 2^-75). The products go smallest first, each a table times a word:
  s = G + D + G D, r = B + s + B s, v = A + A r, by `fixed_point.tab_mul`, whose partial-product rows cost no AND.
- Each product drops its partial products 8 columns below its unit and adds back their bound, so it is its floor or one
  more; the error in v is below 10 2^-W, and v stays in [2^W, 2^(W+1)): v >= A >= 2^W, and v exceeds 2^f 2^W by at most 9
  while 2^f 2^W <= 2^(W+1) (1 - 2^-(2^-F)) < 2^(W+1) - 11 (F = W - 3).
- 2^n v rounds once: n + 127 >= 1 gives a normal word, else v's top 24 bits shift right by 1 - (n + 127) with their guard
  and sticky (a subnormal or zero), and the rounding's carry runs into the exponent field.
- Specials: a NaN gives 0x7FC00000; x >= 0x42B17218 (88.7228394, the first x whose exp rounds past the largest finite word),
  +inf among them, gives +inf; a negative x of magnitude 0x42CFF1B5 (103.972084, the first whose exp is below 2^-150) or
  more, -inf among them, gives +0.
"""
from __future__ import annotations

import decimal
from functools import cache

import numpy as np
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add, const_bits, mux, or_reduce, shr, sub
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.ops.fp32 import F32_NAN, bits_of
from verity.circuits.silicon import fp

from operations.math.fixed_point import DEC, floor_scaled, ge_const, monomials, square, tab_mul, times_const, trim
from operations.math.float import nan_bit, unsigned_less, zero_merged_key

__all__ = ["ex2_approx_in", "ex2_approx_out", "exp_rn", "exp2_table_words", "exp_sub", "nv_expf_in", "nv_expf_out"]

# --- exp(x), correctly rounded --------------------------------------------------------------------------------------------------

F, K, W = 57, 64, 60


#: |x| at and past which exp(x) is +inf (x > 0) and +0 (x < 0): the word's own thresholds
OVERFLOW, UNDERFLOW = 0x42B17218, 0x42CFF1B5


@cache
def _constants() -> dict:
    """log2(e) at K bits (nearest), ln 2 and ln(2)^2 / 2 at W + 24 bits (floor), and the tables A, B, G at W bits (floor)."""
    c = DEC
    ln2 = c.ln(decimal.Decimal(2))
    two_to = [None] + [[floor_scaled(c.exp(c.multiply(c.divide(decimal.Decimal(i), decimal.Decimal(2) ** step), ln2)), W)
                        for i in range(256)] for step in (8, 16, 24)]
    return {"log2e": int(c.multiply(c.divide(decimal.Decimal(1), ln2), decimal.Decimal(2) ** K)
                         .to_integral_value(rounding=decimal.ROUND_HALF_EVEN)),
            "ln2": floor_scaled(ln2, W + 24), "half_ln2_sq": floor_scaled(c.divide(c.multiply(ln2, ln2), decimal.Decimal(2)), W + 24),
            "A": two_to[1], "B": [v - (1 << W) for v in two_to[2]], "G": [v - (1 << W) for v in two_to[3]]}


def exp_rn(C, x):
    """RN(exp(x)), the module's construction."""
    k = _constants()
    X = fp.unpack(C, x)
    # t' = x log2(e) at 2^-F, 9 integer bits, two's complement
    P = trim(times_const(C, X.sig, k["log2e"], 17 + K - F), F + 8)   # sig log2e at 2^-F when e = 133
    dd, _ = sub(C, const_bits(133, 8), X.e_eff, 8)
    T = [b ^ X.s for b in shr(C, P, dd) + [ZERO]]
    n, fr = T[F:], T[:F]
    a, b, c, d = fr[F - 8:], fr[F - 16:F - 8], fr[F - 24:F - 16], fr[:F - 24]
    # 2^f at 2^-W
    dl = times_const(C, d, k["ln2"], F + 24)                           # d ln2 at 2^-W
    dh = d[F - 36:]                                                      # d's top 12 bits, at 2^-36
    sq = square(C, dh)                                         # d_hi^2 at 2^-72
    q = times_const(C, sq, k["half_ln2_sq"], 72 + 24)                  # (d_hi ln2)^2 / 2 at 2^-W
    dpoly = trim(add(C, dl, q, width=W - 24), W - 24)
    mc = monomials(C, c)
    s = trim(tab_mul(C, mc, k["G"], dpoly, W, plus=k["G"], rows=[(dpoly, W)]), W - 16)
    mb = monomials(C, b)
    r = trim(tab_mul(C, mb, k["B"], s, W, plus=k["B"], rows=[(s, W)]), W - 8)
    ma = monomials(C, a)
    v = trim(tab_mul(C, ma, k["A"], r, W, plus=k["A"]), W + 1)
    # 2^n v to f32, subnormals included: E = n + 127 (10-bit two's complement)
    E = add(C, n + [n[-1]], const_bits(127, 10), width=10)
    pos = NOT(OR(C, E[9], NOT(or_reduce(C, E[:9]))))                   # E >= 1
    sh, _ = sub(C, const_bits(1, 10), E, 10)                            # 1 - E, used when E < 1
    y, st = fp.shr_sticky(C, v[W - 24:W + 1], [C.AND(NOT(pos), b) for b in sh])
    sticky = OR(C, or_reduce(C, v[:W - 24]), st)
    mant, g = y[1:], y[0]
    ex = [C.AND(pos, b) for b in E[:8]]                                 # the exponent field when normal, else 0
    word = add(C, mant[:23] + ex, [C.AND(g, OR(C, sticky, mant[0]))], width=31) + [ZERO]
    # specials
    mag = list(x[:31])
    word = mux(C, C.AND(X.s, ge_const(C, mag, UNDERFLOW)), const_bits(0, 32), word)
    word = mux(C, C.AND(NOT(X.s), ge_const(C, mag, OVERFLOW)), const_bits(fp.F32_INF, 32), word)
    return mux(C, X.nan, const_bits(F32_NAN, 32), word)


LOG2E, HALF, MINUS_126 = 0x3FB8AA3B, 0x3F000000, 0xC2FC0000

# --- libdevice's expf -----------------------------------------------------------------------------------------------------------

def _f32(x: float) -> list:
    return const_bits(bits_of(x), 32)


def _sat(C, t):
    """`F32Sat_v1` (``cvt.sat.f32``): t clamped to [+0, 1.0], NaN and -0 to +0."""
    zero = OR(C, t[31], nan_bit(C, t))
    _, below = sub(C, t[:31], const_bits(0x3F800000, 31), 31)
    keep, one = C.AND(below, NOT(zero)), C.AND(NOT(below), NOT(zero))
    return [C.AND(keep, b) ^ (one if (0x3F800000 >> i) & 1 else ZERO) for i, b in enumerate(t[:31])] + [ZERO]


def jb_low_byte(C, s):
    """The low byte of ``fma.rm(s, 252, 12582913)`` for s in [+0, 1]: ``1 + floor(s * 252)``. With ``s = sig * 2^(e - 150)``,
    ``floor(s * 252)`` is the top 9 bits of the 32-bit ``sig * 252 = sig * 256 - sig * 4`` shifted right by ``127 - e``, and 0
    below e = 119."""
    e = list(s[23:31])
    sig = list(s[:23]) + [or_reduce(C, e)]
    P, _ = sub(C, [ZERO] * 8 + sig, [ZERO] * 2 + sig, 32)
    _, below = sub(C, e, const_bits(119, 8), 8)
    k = shr(C, P[23:], [NOT(b) for b in e[:4]], zero_if=below)
    return add(C, k[:8], [], cin=ONE, width=8)


def nv_expf_in(C, x):
    """libdevice's expf up to its ``ex2.approx.ftz.f32``: the ex2 operand ``f = x*log2e - j`` (two fma.rn, log2e's hi/lo split) and the
    low byte L of ``jb = fma.rm(sat(x * log2e/252 + 0.5), 252, 12582913)``, the exponent field `F32BitsShl23_v1` makes 2^j of.

    sat is in [+0, 1], so jb is ``12582913 + floor(sat * 252)``, in [2^23, 2^24) with mantissa field ``0x400000 + L``, L in
    [1, 253] (`jb_low_byte`): jb's bit 8 (the scale's sign) is 0 and ``j = jb - 12583039`` is ``L - 127`` exactly, made here
    from L (``-j`` is -0 at j = +0, as `F32Neg_v1` makes it)."""
    t = fp.f32_fma(C, x, const_bits(0x3BBB989D, 32), _f32(0.5))
    L = jb_low_byte(C, _sat(C, t))
    v, _ = sub(C, const_bits(127, 8), L, 8)
    s = v[7]
    neg_j = fp.round_f32(C, s, const_bits(133, 9), 0, add(C, [b ^ s for b in v[:7]], [s], width=7), ONE, underflow=False)
    f = fp.f32_fma(C, x, const_bits(0x3FB8AA3B, 32), neg_j)
    f = fp.f32_fma(C, x, const_bits(0x32A57060, 32), f)
    return [f, L]


def nv_expf_out(C, e, L):
    """``F32Mul_v1(e, F32BitsShl23_v1(jb))`` from jb's low byte L (jb's bit 8 is 0): e scaled by 2^(L - 127), F32Mul_v1's NaN
    words."""
    return fp.f32_mul(C, e, [ZERO] * 23 + list(L) + [ZERO], ir_nan=True)


def _key_of(bits: int) -> int:
    """`float.zero_merged_key` of a constant word."""
    return ~bits & 0xFFFFFFFF if bits >> 31 and bits & 0x7FFFFFFF else (bits | 0x80000000) & 0xFFFFFFFF


def _ex2_in(C, t):
    """(the MUFU.EX2 operand, whether t < -126): ``t * 0.5`` (F32Mul_v1) below -126, else t; a NaN is not below."""
    small = C.AND(NOT(nan_bit(C, t)), unsigned_less(C, zero_merged_key(C, t), const_bits(_key_of(MINUS_126), 32)))
    return mux(C, small, fp.f32_mul(C, t, const_bits(HALF, 32), ir_nan=True), list(t)), small


def _ex2_out(C, y, small):
    """``y * y`` (F32Mul_v1) where t was below -126, else y."""
    return mux(C, small, fp.f32_mul(C, y, y, ir_nan=True), list(y))


def ex2_approx_in(C, t):
    op, small = _ex2_in(C, t)
    return [op, [small]]


def ex2_approx_out(C, y, small):
    return _ex2_out(C, y, small[0])


# --- Triton's exp(x - m), and the exp2 table --------------------------------------------------------------------------------------

def ex2_approx(C, t):
    """``ex2.approx.f32`` (not .ftz) as ptxas 12.9 lowers it on sm_120: ``t < -126`` (ordered) halves t before MUFU.EX2 and
    squares the result (FMUL, subnormals kept)."""
    small = f32_gt(C, fp.f32_const(MINUS_126), t)[0]
    y = BM.mufu_ex2(C, mux(C, small, fp.f32_mul(C, t, fp.f32_const(HALF)), list(t)))
    return mux(C, small, fp.f32_mul(C, y, y), y)


def exp_sub(C, x, m):
    """Triton's ``tl.exp(x - m)`` on f32: ``ex2.approx.f32(RN(RN(x - m) * log2(e)))``."""
    return ex2_approx(C, fp.f32_mul(C, fp.f32_sub(C, x, m), fp.f32_const(LOG2E)))


def exp2_table_words() -> list[int]:
    """The exp2 table rint(127 2^(-t/16)) for t in 0..255 as 16-bit words in leaf order, an entry's low word first."""
    entries = np.rint(127.0 * np.exp2(-np.arange(256) / 16.0)).astype(np.int64)
    return [int(v) >> 16 * k & 0xFFFF for v in entries for k in range(2)]


def exp2f(o, x):
    """libdevice's exp2f over the steps ``o`` (`operations.steps.TypedOps`): MUFU.EX2 of x, halved below -126 and the result
    squared."""
    c = o.geu(x, o.word(MINUS_126))
    e = o.ex2(o.sel(c, x, o.mul(x, o.word(HALF))))
    return o.sel(c, e, o.mul(e, e))
