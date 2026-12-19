"""The GPU math library's routines on one f32 word, as the instruction sequences that compute them: Python ints, each
arithmetic step the word primitive's evaluator. `libdevice_reference` reads them."""
from __future__ import annotations

import math
import struct
from functools import cache

import numpy as np

from verity.circuits.ops.fp32 import F32_NAN, F32Add, F32AddV2, F32Fma, F32FmaFtzV2, F32FmaV2, F32Mul, F32MulFtzV2, F32MulV2, bits_of
from verity.circuits.ops.mufu import MufuEx2Ftz, MufuRcpFtz, MufuTanh
from verity.circuits.ops.scalar import F32BitsShl23, F32Fmaxf, F32Neg, F32Sat

from operations.math.float_reference import GPU_NAN, fma_round_down, is_nan
from operations.math.log import (
    LG2_COEFFS,
    LG2_OFFSET_BITS,
    LG2_SCALE,
    LG2_SHIFT,
    LG2_SQUARE_FROM,
    LN2_BITS,
    LOG1PF_POLY,
    LOG2F_LOG2E,
    LOG2F_MASK,
    LOG2F_OFFSET,
    LOG2F_POLY,
    LOG_INVALID_NAN,
    LOGF_POLY,
    ONE_BITS,
    TWO_P23_BITS,
    lg2_fit,
)

__all__ = ["add_ftz", "add_rz_ftz", "ex2_approx", "exp2_polynomial", "fdividef_reciprocal", "fma_ftz", "mufu_lg2",
           "mufu_lg2_mantissa", "mul_ftz", "nv_exp2f", "nv_expf", "nv_log1pf", "nv_log1pf_gpu", "nv_log2f", "nv_logf",
           "nv_logf_gpu", "sigmoid_accurate", "sigmoid_tanh_approx"]

INF, NEG_INF = 0x7F800000, 0xFF800000
HALF, ONE = 0x3F000000, 0x3F800000

# --- flush-to-zero arithmetic, logf and log1pf ------------------------------------------------------------------------------------

M32 = 0xFFFFFFFF


TWO_M23_BITS = 0x34000000


FLT_MIN_BITS = 0x00800000


def _neg_not_nan(a: int) -> bool:
    return a >= 0x80000000 and (a & 0x7FFFFFFF) <= 0x7F800000


def _f(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & M32))[0]


def _u(x: float) -> int:
    """RN-even fp32 word of the double `x` (struct rounds to nearest-even; overflow -> inf)."""
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def _ftz(u: int) -> int:
    u &= M32
    return u & 0x80000000 if (u & 0x7F800000) == 0 and (u & 0x7FFFFF) else u


def _round_exact(s: float, e: float) -> int:
    """fp32 word of the exact value s + e (s double, |e| <= ulp(s)/2 from TwoSum), RN-even."""
    r = _u(s)
    if e == 0.0 or math.isinf(s) or math.isnan(s):
        return r
    rf = _f(r)
    if rf == s:
        return r
    lo, hi = (math.nextafter(rf, -math.inf), rf) if rf > s else (rf, math.nextafter(rf, math.inf))
    if (lo + hi) * 0.5 == s:
        return _u(hi) if e > 0 else _u(lo)
    return r


def fma_ftz(a: int, b: int, c: int) -> int:
    """`fma.rn.ftz.f32` on words."""
    fa, fb, fc = _f(_ftz(a)), _f(_ftz(b)), _f(_ftz(c))
    p = fa * fb
    if math.isinf(p) or math.isnan(p) or math.isinf(fc) or math.isnan(fc):
        return _ftz(_u(p + fc))
    s = p + fc
    bb = s - p
    e = (p - (s - bb)) + (fc - bb)
    return _ftz(_round_exact(s, e))


def mul_ftz(a: int, b: int) -> int:
    return _ftz(_u(_f(_ftz(a)) * _f(_ftz(b))))


def add_ftz(a: int, b: int) -> int:
    fa, fb = _f(_ftz(a)), _f(_ftz(b))
    s = fa + fb
    if math.isinf(s) or math.isnan(s):
        return _ftz(_u(s))
    bb = s - fa
    e = (fa - (s - bb)) + (fb - bb)
    return _ftz(_round_exact(s, e))


def add_rz_ftz(a: int, b: int) -> int:
    """`add.rz.ftz.f32`: a + b rounded TOWARD ZERO in fp32 (libdevice `__fadd_rz`) -- the v2 evaluator (F-stoch-r17-01 fix).

    The exact sum is s + e (TwoSum in double: exact for fp32 operands); r = RN32(s) is stepped ONE fp32 ulp toward zero when its
    magnitude exceeds the exact value (RN rounded away from zero, or RN landed on s while e pulls the exact value inside it); RZ never
    overflows to inf from a finite sum (it saturates at FLT_MAX); a zero sum keeps its sign.  The same rule the GPU-validated numpy
    transcription `library/circuits/op_circuits/numerics/libdevice.py::add_rz_f32` applies (np.nextafter on float32 = one f32 ulp)."""
    fa, fb = _f(_ftz(a)), _f(_ftz(b))
    s = fa + fb
    if s == 0.0 or math.isnan(s):
        return _ftz(_u(s))
    if math.isinf(s):                            # only when an operand is infinite: fp32 operands cannot overflow a double sum
        return _ftz(_u(s))
    bb = s - fa
    e = (fa - (s - bb)) + (fb - bb)              # exact = s + e
    r = _u(s)
    rf = _f(r)
    if math.isinf(rf):                           # RN32 overflowed a finite sum: toward zero saturates at the largest finite word
        return (r & 0x80000000) | 0x7F7FFFFF
    if abs(rf) > abs(s) or (rf == s and e != 0.0 and (e < 0) == (s > 0)):
        if r & 0x7FFFFFFF:
            r = (r & 0x80000000) | ((r & 0x7FFFFFFF) - 1)      # one fp32 ulp toward zero
    return _ftz(r)


def _i32(u: int) -> int:
    u &= M32
    return u - (1 << 32) if u & 0x80000000 else u


def nv_logf(a: int, ftz: bool = True) -> int:
    """libdevice `__nv_logf` on an fp32 word (FTZ); with `ftz` False its build without flush-to-zero, whose 2^23 scaling of an
    input below FLT_MIN is ``mul.rn.f32`` (exact), so a subnormal's log is finite. No later operand or result of either build is
    subnormal, so the builds differ only in that scaling."""
    a &= M32
    small = _f(a) < _f(FLT_MIN_BITS)
    a2 = (mul_ftz(a, TWO_P23_BITS) if ftz else _u(_f(a) * 8388608.0)) if small else a
    i0 = 0xC1B80000 if small else 0
    ai = _i32(a2)
    e = (ai - 1059760811) & -8388608
    e_i32 = _i32(e & M32)
    m = (ai - e_i32) & M32
    i2 = fma_ftz(_u(float(e_i32)), TWO_M23_BITS, i0)
    f = add_ftz(m, 0xBF800000)
    r = fma_ftz(LOGF_POLY[0], f, LOGF_POLY[1])
    for k in LOGF_POLY[2:]:
        r = fma_ftz(r, f, k)
    r = fma_ftz(r, f, 0xBF000000)
    r = mul_ftz(r, f)
    r = fma_ftz(r, f, f)
    r = fma_ftz(i2, LN2_BITS, r)
    if a2 >= 0x7F800000:
        r = LOG_INVALID_NAN if _neg_not_nan(a2) else fma_ftz(a2, 0x7F800000, 0x7F800000)
    if (a2 & 0x7FFFFFFF) == 0:
        r = 0xFF800000
    return r


def nv_log1pf(a: int) -> int:
    """libdevice `__nv_log1pf` on an fp32 word (FTZ): `__fadd_rz(a, 1.0f)` is a TRUE toward-zero add (`add_rz_ftz`; F-stoch-r17-01 fix),
    then the binade selector and the polynomial (`_log1pf_from_sum`).  The sum feeds only the selector, so the fix moves exactly one
    word of the whole fp32 domain (a = 0x3EFFFFFF, positive) and none in the Gumbel lane's domain a = -u, u in [2^-31', 1):
    `GumbelNoiseLane_v1` is the same function it was (exhaustive, test_sampling_rows)."""
    return _log1pf_from_sum(a & M32, add_rz_ftz(a & M32, ONE_BITS))


def _gpu_nan_word(u: int) -> int:
    return GPU_NAN if is_nan(u) else u


def nv_logf_gpu(a: int, ftz: bool = True) -> int:
    """`nv_logf` with every NaN result `LOG_NAN`, the GPU's (`NvLogf_v2`; without `ftz`, `NvLogf_v4`); every other word is
    `nv_logf`'s."""
    return _gpu_nan_word(nv_logf(a, ftz))


def nv_log1pf_gpu(a: int) -> int:
    """`nv_log1pf` with every NaN result `LOG_NAN`, the GPU's; every other word is `nv_log1pf`'s."""
    return _gpu_nan_word(nv_log1pf(a))


def _log1pf_from_sum(a: int, s: int) -> int:
    """The body of libdevice `__nv_log1pf` after its first instruction: `s` = the `__fadd_rz(a, 1.0f)` word (v1 model or true RZ)."""
    si = _i32(s)
    e = (si - 1061158912) & -8388608
    e_i32 = _i32(e & M32)
    m1 = (_i32(a) - e_i32) & M32
    t = (1082130432 - e_i32) & M32
    r0 = fma_ftz(0x3E800000, t, 0xBF800000)
    u = add_ftz(m1, r0)
    ef = mul_ftz(_u(float(e_i32)), TWO_M23_BITS)
    r = fma_ftz(LOG1PF_POLY[0], u, LOG1PF_POLY[1])
    for k in LOG1PF_POLY[2:]:
        r = fma_ftz(r, u, k)
    r = fma_ftz(r, u, 0xBF000000)
    r = mul_ftz(r, u)
    r = fma_ftz(r, u, u)
    r = fma_ftz(ef, LN2_BITS, r)
    if a >= 0x7F800000:
        if _i32(a) > -1082130432:
            r = LOG_INVALID_NAN if _neg_not_nan(a) else fma_ftz(a, 0x7F800000, 0x7F800000)
        if (a & 0x7FFFFFFF) == 0:
            r = 0x80000000
    return r


# --- MUFU.LG2 ---------------------------------------------------------------------------------------------------------------------

@cache
def _square() -> tuple[int, ...]:
    f = lg2_fit()
    return tuple(int(q) for q in f.square(np.arange(1 << f.nb)))


def lg2_fraction(m: int, c0: str = "C0") -> int:
    """v(m): the interpolator's fraction of log2(1.m) in units of 2^-36."""
    f = lg2_fit(c0)
    g, u = m >> f.nb, m & ((1 << f.nb) - 1)
    return (f.C0[g] + f.C1[g] * u + ((f.C2[g] * _square()[u]) << f.square_shift)) >> f.shift


def mufu_lg2(x: int, c0: str = "C0") -> int:
    """`lg2.approx.ftz.f32` on an f32 word (the module docstring's rule)."""
    x &= 0xFFFFFFFF
    E, m = (x >> 23) & 0xFF, x & 0x7FFFFF
    if E == 0:
        return NEG_INF
    if x >> 31 or (E == 255 and m):
        return GPU_NAN
    if E == 255:
        return INF
    neg = E < 127
    v = lg2_fraction(m, c0) if m or neg else 0
    M = (((E + 1) & 0x7F) << 36 | v) ^ (((1 << 43) - 1) if neg else 0)
    if M == 0:
        return 0
    n = M.bit_length()
    mant = (M >> (n - 24) if n >= 24 else M << (24 - n)) & 0x7FFFFF
    return neg << 31 | (n + 90) << 23 | mant


def truncated_square(u):
    """Q(u) for a 17-bit offset (an int, or an array of integers wide enough for 2^16): the folded partial products of u^2 (u_a
    at column 2a, u_a u_b at a + b + 1 for a < b) in columns >= 19, shifted right by 19."""
    nb, p = LG2_OFFSET_BITS, LG2_SQUARE_FROM
    bit = [(u >> a) & 1 for a in range(nb)]
    q = u * 0
    for a in range(nb):
        if 2 * a >= p:
            q = q + (bit[a] << (2 * a - p))
        for b in range(max(a + 1, p - a - 1), nb):
            q = q + ((bit[a] & bit[b]) << (a + b + 1 - p))
    return q


def lg2_interpolant(m: int) -> int:
    """G at the mantissa m: ``(C0[g] + C1[g] u + C2[g] Q(u)) >> 2``, g = m >> 17, u = m mod 2^17."""
    c0, c1, c2 = LG2_COEFFS[m >> LG2_OFFSET_BITS]
    u = m & ((1 << LG2_OFFSET_BITS) - 1)
    return (c0 + c1 * u + c2 * truncated_square(u)) >> LG2_SHIFT


def mufu_lg2_mantissa(x: int) -> int:
    """MUFU.LG2 of 1.m, m = x & 0x7FFFFF: G 2^-36 rounded toward zero, and +0 at m = 0."""
    m = x & 0x7FFFFF
    if m == 0:
        return 0
    G = lg2_interpolant(m)
    e = G.bit_length() - 1
    frac = G << (23 - e) if e <= 23 else G >> (e - 23)
    return (e + 127 + LG2_SCALE) << 23 | frac & 0x7FFFFF


# --- exp, exp2, log2, the reciprocal and the sigmoid ----------------------------------------------------------------------------

def nv_expf(x: int) -> int:
    """The same sequence evaluated directly on one f32 encoding (for probes / difftests; `NvExpf` is the Program-side
    statement of it and the two are asserted equal by the tests)."""
    t = F32Fma.evaluate(x, 0x3BBB989D, 0x3F000000)
    s = F32Sat.evaluate(t)
    jb = fma_round_down(s, bits_of(252.0), bits_of(12582913.0), F32_NAN)
    j = F32Add.evaluate(jb, bits_of(-12583039.0))
    f = F32Fma.evaluate(x, 0x3FB8AA3B, F32Neg.evaluate(j))
    f = F32Fma.evaluate(x, 0x32A57060, f)
    return F32Mul.evaluate(MufuEx2Ftz.evaluate(f), F32BitsShl23.evaluate(jb))


def sigmoid_accurate(x: int) -> int:
    """The SASS of `sigmoid_accurate` instruction by instruction on one f32 encoding (FSETP.GE, FSEL and the LOP3 sign OR as they
    are; the probes' and tests' reference for `NvSigmoid_v1`)."""
    h = F32Mul.evaluate(x, 0x3F000000)
    ah = h & 0x7FFFFFFF
    a = F32Mul.evaluate(ah, 0x4038AA3B)
    s = F32Mul.evaluate(h, h)
    poly = not _f(ah) >= _f(0x3F19999A)
    big = _f(ah) >= _f(0x41102CB4)
    p = F32Fma.evaluate(s, 0x3C80F082, 0xBD563CAE)
    e = MufuEx2Ftz.evaluate(a)
    p = F32Fma.evaluate(s, p, 0x3E085941)
    d = F32Add.evaluate(e, 0x3F800000)
    p = F32Fma.evaluate(s, p, 0xBEAAA9ED)
    q = F32Fma.evaluate(s, p, 0)
    r = MufuRcpFtz.evaluate(d)
    t = 0x3F800000 if big else F32Fma.evaluate(r, 0xC0000000, 0x3F800000)
    t |= h & 0x80000000
    if poly:
        t = F32Fma.evaluate(h, q, h)
    return F32Fma.evaluate(t, 0x3F000000, 0x3F000000)


def ex2_approx(t: int) -> int:
    """``ex2.approx.f32``: MUFU.EX2 of t, halved below -126 and the result squared."""
    if is_nan(t) or not _f(t) < -126.0:
        return MufuEx2Ftz.evaluate(t)
    y = MufuEx2Ftz.evaluate(F32Mul.evaluate(t, HALF))
    return F32Mul.evaluate(y, y)


def nv_exp2f(x: int) -> int:
    """libdevice's exp2f: `ex2_approx` with an unordered compare (a NaN takes the direct path) and the GPU's NaN words."""
    if is_nan(x) or _f(x) >= -126.0:
        return MufuEx2Ftz.evaluate(x)
    e = MufuEx2Ftz.evaluate(F32MulV2.evaluate(x, HALF))
    return F32MulV2.evaluate(e, e)


def exp2_polynomial(x: int) -> int:
    """x clamped at -127, split at its floor r (fma.rm against 2^23 + 2^22), a cubic in the fraction, r added to the exponent."""
    rounding = 0x4B400000
    xc = F32Fmaxf.evaluate(x, 0xC2FE0000)
    r = fma_round_down(xc, ONE, rounding, GPU_NAN)
    f = _sub(xc, _sub(r, rounding))
    o = 0x3D9DF09D
    for c in (0x3E6906A4, 0x3F31F519, ONE):
        o = F32FmaV2.evaluate(o, f, c)
    return (F32BitsShl23.evaluate(r) + o) & M32


def nv_log2f(x: int) -> int:
    """libdevice's log2f."""
    p0 = is_nan(x) or _f(x) >= _f(0x00800000)
    xs = x if p0 else F32MulV2.evaluate(x, TWO_P23_BITS)
    e = (xs + LOG2F_OFFSET) & LOG2F_MASK
    f = F32AddV2.evaluate((xs - e) & M32, 0xBF800000)
    p = F32FmaV2.evaluate(f, LOG2F_POLY[0], LOG2F_POLY[1])
    for c in LOG2F_POLY[2:]:
        p = F32FmaV2.evaluate(f, p, c)
    ef = F32FmaV2.evaluate(bits_of(float(e - (1 << 32) if e >> 31 else e)), 0x34000000, 0 if p0 else 0xC1B80000)
    y = F32AddV2.evaluate(ef, F32FmaV2.evaluate(f, LOG2F_LOG2E, F32MulV2.evaluate(f, F32MulV2.evaluate(f, p))))
    if xs >= INF:
        y = F32FmaV2.evaluate(xs, INF, INF)
    return NEG_INF if xs & 0x7FFFFFFF == 0 else y


def fdividef_reciprocal(x: int) -> int:
    """``__fdividef(1, x)``: MUFU.RCP of x, scaled by 2^24 below 2^-126 and the result scaled back."""
    p = is_nan(x) or _f(x & 0x7FFFFFFF) >= _f(0x00800000)
    r = MufuRcpFtz.evaluate(x if p else F32MulV2.evaluate(x, 0x4B800000))
    return F32MulV2.evaluate(r, ONE if p else 0x4B800000)


def sigmoid_tanh_approx(x: int) -> int:
    """0.5 tanh(0.5 x) + 0.5 under fast math: FMUL.FTZ, MUFU.TANH, FFMA.FTZ."""
    return F32FmaFtzV2.evaluate(MufuTanh.evaluate(F32MulFtzV2.evaluate(x, HALF)), HALF, HALF)


def _sub(a: int, b: int) -> int:
    r = bits_of(_f(a) - _f(b)) if not (is_nan(a) or is_nan(b)) else GPU_NAN
    return GPU_NAN if is_nan(r) else r
