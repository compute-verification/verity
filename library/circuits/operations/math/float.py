"""The floating-point scalar routines: one Boolean Definition per function, each element of its ports a word LSB first.

    F32Subtract_v1{NAN}                         (a, b: f32) -> f32               RN(a - b), subnormals kept
    F32MultiplyAddRoundDown_v1{NAN}             (a, b, c: f32) -> f32            fma.rm.f32
    F32AddPositiveZero_v1                       (x: f32) -> f32                  x + +0, a NaN the primitive's word
    F32MultiplyConstant_v1{K, FTZ}              (x: f32) -> f32                  RN(x * K) for the f32 word K, folded
    F32MultiplyToF64_v1                         (a, b: f32) -> f64               the exact product as an f64
    F64Multiply_v1                              (a, b: f64) -> f64               RN(a * b), subnormals kept
    F32GreaterThan_v1                           (a, b: f32) -> bit               a > b, NaN false, +0 == -0
    F32GreaterOrEqualUnordered_v1               (a, b: f32) -> bit               setp.geu.f32
    F32LessThanFlushToZero_v1                   (a, b: f32) -> bit               setp.lt.ftz.f32
    F32CompareZeroFlushToZero_v1{COMPARISON}    (x: f32) -> bit                  setp.ne / setp.gt .ftz.f32 x, 0
    F32Maximum_v1                               (a, b: f32) -> f32               NaN-propagating max, a on a tie
    F32SquareRoot_v1                            (x: f32) -> f32                  sqrt.rn.f32, NaN 0x7FC00000
    F32CeilingFlushToZero_v1                    (x: f32) -> f32                  cvt.rpi.ftz.f32.f32
    F32RoundToInteger_v1                        (x: f32) -> f32                  rint: nearest integer, ties to even
    F32Exponential_v1, F32Logarithm_v1, F32HyperbolicTangent_v1   (x: f32) -> f32    correctly rounded
    Bf16HyperbolicTangent_v1                    (x: bf16) -> bf16                bf16(RN32(tanh(f32(x))))
    DivisionNumeratorScale_v1                   (a, b: f32) -> f32               div.full.f32's scaling of a by b's range
    F32ToS8Truncate_v1                          (x: f32) -> s8                   cvt.rzi.s8.f32, saturating
    F32ToI64Truncate_v1                         (x: f32) -> s64                  cvt.rzi.s64.f32, saturating
    F32ToU32TruncateLowByte_v1                  (x: f32) -> u8                   the u32 truncation's low byte, 0xFF saturated
    F64ToU32RoundSaturate_v1                    (x: f64) -> u32                  cvt.rni.sat.u32.f64
    F16WidenToF32_v1                            (h: f16) -> f32
    F32NarrowToF16_v1                           (x: f32) -> f16                  cvt.rn.f16.f32
    F32NarrowToBf16_v1{SATURATE}                (x: f32) -> bf16                 cvt.rn(.satfinite).bf16.f32, NaN 0x7FFF
    E8m0WidenToBf16_v1{ROUTINE}                 (x: e8m0) -> bf16
    F32ToOrderKey_v1, F32FromOrderKey_v1        (x: f32) -> u32, (k: u32) -> f32 the radix-sort key of an f32 and back
    PowerOfTwoCeiling_v1                        (y: f32) -> f32                  the power of two at or above max(|y|, 1e-10)
    PowerOfTwoCeilingExponent_v1                (s: f32) -> u8                   bits 23..30 of bits(s) + 0x7FFFFF
    Bf16IsNotANumber_v1                         (x: bf16) -> bit                 its word body on bits

``NAN`` names the word a NaN result takes: "canonical" 0x7FC00000, "gpu" 0x7FFFFFFF. The reference is `float_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import (
    NOT,
    ONE,
    OR,
    ZERO,
    add,
    and_reduce,
    const_bits,
    mux,
    or_reduce,
    shl_window,
    sub,
)
from verity.circuits.boolean.trace import definition, part
from verity.circuits.defs import CompositeDefinition, bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import int8 as I8
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean.scalar import f32_key as _key
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn
from verity.circuits.ops.boolean.versions import lift_body
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from op_circuits.registry.boolean_activation import tanh_bf16
from op_circuits.registry.boolean_deepgemm import _ceil as _power_of_two_ceiling_body
from op_circuits.registry.boolean_dsa import flat
from op_circuits.registry.boolean_tanh import TANH_FN, tanh_f32
from op_circuits.registry.boolean_transcendental import exp_rn, log_rn
from op_circuits.registry.token_select_nan_first import Bf16IsNan as _bf16_is_nan_words

__all__ = ["Bf16HyperbolicTangent", "Bf16IsNotANumber", "DivisionNumeratorScale", "E8m0WidenToBf16", "F16WidenToF32",
           "F32AddPositiveZero", "F32CeilingFlushToZero", "F32CompareZeroFlushToZero", "F32Exponential", "F32FromOrderKey",
           "F32GreaterOrEqualUnordered", "F32GreaterThan", "F32HyperbolicTangent", "F32LessThanFlushToZero", "F32Logarithm",
           "F32Maximum", "F32MultiplyAddRoundDown", "F32MultiplyConstant", "F32MultiplyToF64", "F32NarrowToBf16",
           "F32NarrowToF16", "F32RoundToInteger", "F32SquareRoot", "F32Subtract", "F32ToI64Truncate", "F32ToOrderKey",
           "F32ToS8Truncate", "F32ToU32TruncateLowByte", "F64Multiply", "F64ToU32RoundSaturate", "NANS", "PowerOfTwoCeiling",
           "PowerOfTwoCeilingExponent"]

BIT = BL.BIT
U8 = E8M0 = Array(8, BIT)
F16 = BF16 = Array(16, BIT)
F32 = U32 = Array(32, BIT)
F64 = I64 = Array(64, BIT)
_X = (("x", F32),)
_AB = (("a", F32), ("b", F32))
F16_NAN = 0x7FFF

#: the word each ``NAN`` value gives a NaN result
NANS = {"canonical": fp.F32_QNAN, "gpu": fp.F32_NAN_PTX}


def _scalar(name: str, build, params, ret, doc: str):
    return definition(name, 1, build, params, ret, doc=doc)


def _nan(S) -> int:
    if S.NAN not in NANS:
        raise ValueError(f"NAN={S.NAN!r}: one of {sorted(NANS)}")
    return NANS[S.NAN]


# --- arithmetic -------------------------------------------------------------------------------------------------------------

F32Subtract = part("F32Subtract", ("NAN",), lambda S: (_AB, F32), lambda C, S, a, b: fp.f32_sub(C, a, b, nan_word=_nan(S)),
                   "FSUB: RN(a - b), IEEE zero signs, subnormals kept, every NaN result the word ``NAN`` names")
F32MultiplyAddRoundDown = part(
    "F32MultiplyAddRoundDown", ("NAN",), lambda S: ((("a", F32), ("b", F32), ("c", F32)), F32),
    lambda C, S, a, b, c: fp.f32_fma(C, a, b, c, rm=True, nan_word=_nan(S)),
    "fma.rm.f32: a * b + c rounded once toward -infinity, every NaN result the word ``NAN`` names")
F32AddPositiveZero = EW.specialized("F32AddPositiveZero", 1, [],
                                    lambda S: lambda C, x: fp.f32_add(C, x, fp.f32_const(0), ir_nan=True), lambda S: (_X, F32),
                                    doc="x + +0 (FADD), so -0 is +0; a NaN result the primitive's word")


def _multiply_constant(S):
    if S.FTZ:
        return lambda C, x: BA.F32MulFtz.build(C, x, const_bits(S.K, 32))
    return lambda C, x: fp.f32_mul(C, x, const_bits(S.K, 32))


F32MultiplyConstant = EW.specialized("F32MultiplyConstant", 1, ["K", "FTZ"], _multiply_constant, lambda S: (_X, F32),
                                     doc="RN(x * K) for the f32 word K, folded into the gates: FMUL, or FMUL.FTZ under FTZ")
F32MultiplyToF64 = _scalar("F32MultiplyToF64", I8.f32_mul_wide, _AB, F64,
                           "the 48-bit significand product of two f32s as an f64, exact and normal; zeros signed")
F64Multiply = _scalar("F64Multiply", I8.f64_mul, (("a", F64), ("b", F64)), F64,
                      "RN(a * b) on f64 words, subnormals kept, overflow to infinity")
DivisionNumeratorScale = _scalar("DivisionNumeratorScale", BM.div_full_scale_a_gpu, _AB, F32,
                                 "div.full.f32's scaling of the numerator a by the range of b, each scaling's NaN 0x7FFFFFFF")


# --- comparison -------------------------------------------------------------------------------------------------------------

def _all_any(C, x):
    ab = [C.AND(x[i], x[i + 1]) for i in range(0, len(x) - 1, 2)]
    odd = [x[-1]] if len(x) % 2 else []
    return and_reduce(C, ab + odd), or_reduce(C, [x[2 * i] ^ x[2 * i + 1] ^ p for i, p in enumerate(ab)] + odd)


def _paired_key(C, x):
    """`scalar.f32_key` with the exponent's AND and OR sharing their first-level pairs."""
    m, e, s = x[:23], x[23:31], x[31]
    (e_all, e_any), m_any = _all_any(C, e), or_reduce(C, m)
    nan = C.AND(e_all, m_any)
    neg = C.AND(s, OR(C, e_any, m_any))
    return nan, [b ^ neg for b in x[:31]] + [NOT(neg)]


def _geu(C, a, b):
    na, ka = _paired_key(C, a)
    nb, kb = _paired_key(C, b)
    return [NOT(C.AND(NOT(OR(C, na, nb)), gt_u(C, kb, ka)))]


def _exponent_any_all(C, w):
    e = w[23:31]
    p = [C.AND(e[i], e[i + 1]) for i in range(0, 8, 2)]
    return or_reduce(C, [e[i] ^ e[i + 1] ^ q for i, q in zip(range(0, 8, 2), p)]), and_reduce(C, p)


def _lt_ftz(C, a, b):
    """A flushed operand's magnitude is its raw 31 bits when its exponent is nonzero and 0 otherwise; opposite signs give a's
    sign unless both flush to zero; a NaN operand gives 0."""
    (anz, aall), (bnz, ball) = _exponent_any_all(C, a), _exponent_any_all(C, b)
    _, lt = sub(C, a[:31], b[:31], 31)
    _, gt = sub(C, b[:31], a[:31], 31)
    mag_lt, mag_gt = C.AND(lt, bnz), C.AND(gt, anz)
    sa, sb = a[31], b[31]
    same = mag_lt ^ C.AND(sa, mag_gt ^ mag_lt)
    apart = C.AND(sa, NOT(C.AND(NOT(anz), NOT(bnz))))
    r = same ^ C.AND(sa ^ sb, apart ^ same)
    nan_a, nan_b = C.AND(aall, or_reduce(C, a[:23])), C.AND(ball, or_reduce(C, b[:23]))
    return [C.AND(r, C.AND(NOT(nan_a), NOT(nan_b)))]


class _Shared:
    """``C`` whose AND of two forms already ANDed, in either order, reuses that bit: a lowering that runs the builder on a
    circuit without sharing would otherwise make an OR's AND twice."""

    def __init__(self, C):
        self.C, self.ands = C, {}

    def AND(self, a, b):
        key = frozenset((a.key(), b.key()))
        if key not in self.ands:
            self.ands[key] = self.C.AND(a, b)
        return self.ands[key]

    def __getattr__(self, name):
        return getattr(self.C, name)


def _normal(C, x):
    """x is neither a zero nor a subnormal nor a NaN."""
    e = list(x[23:31])
    return C.AND(or_reduce(C, e), NOT(C.AND(and_reduce(C, e), or_reduce(C, x[:23]))))


#: the comparisons with zero, each on a flushed x
COMPARISONS = {
    "not_equal": lambda C, x: [_normal(C, x)],
    "greater": lambda C, x: [C.AND(NOT(x[31]), _normal(C, x))],
}


def _compare_zero(C, S, x):
    if S.COMPARISON not in COMPARISONS:
        raise ValueError(f"COMPARISON={S.COMPARISON!r}: one of {sorted(COMPARISONS)}")
    return COMPARISONS[S.COMPARISON](_Shared(C), x)


F32GreaterThan = _scalar("F32GreaterThan", f32_gt, _AB, BIT, "a > b on f32 words: a NaN compares false, +0 == -0")
F32GreaterOrEqualUnordered = _scalar("F32GreaterOrEqualUnordered", _geu, _AB, BIT,
                                     "setp.geu.f32: not the ordered b > a, so a NaN on either side gives 1")
F32LessThanFlushToZero = _scalar("F32LessThanFlushToZero", _lt_ftz, _AB, BIT, "setp.lt.ftz.f32: subnormals as zero, NaN false")
F32CompareZeroFlushToZero = part("F32CompareZeroFlushToZero", ("COMPARISON",), lambda S: (_X, BIT), _compare_zero,
                                 "setp.ne.ftz.f32 x, 0 or setp.gt.ftz.f32 x, 0 by ``COMPARISON``: a subnormal is zero, NaN false")


def _maximum(C, a, b):
    na, ka = _key(C, a)
    nb, kb = _key(C, b)
    r = mux(C, gt_u(C, kb, ka), list(b), list(a))
    return mux(C, NOT(C.AND(NOT(na), NOT(nb))), const_bits(fp.F32_QNAN, 32), r)


F32Maximum = _scalar("F32Maximum", _maximum, _AB, F32, "max(a, b): a NaN on either side 0x7FC00000, a on a tie (+0 == -0)")


# --- roots, rounding and transcendentals ------------------------------------------------------------------------------------

def _square_root(C, x):
    """sqrt.rn's NaN 0x7FFFFFFF made 0x7FC00000: no other root has bits 22 to 30 all set."""
    r = f32_sqrt_rn(C, x)
    keep = NOT(and_reduce(C, r[22:31]))
    return [C.AND(keep, b) for b in r[:22]] + list(r[22:])


def _ceiling_ftz(C, x):
    """For 127 <= e < 150 x with its 150 - e fraction bits cleared, plus one past them when x is positive and any was set;
    below, +1.0 for a positive normal and the zero of the sign otherwise; from 150 x itself; a NaN 0x7FFFFFFF."""
    m, e, s = list(x[:23]), list(x[23:31]), x[31]
    nan = C.AND(and_reduce(C, e), or_reduce(C, m))
    lt127 = sub(C, e, const_bits(127, 8), 8)[1]
    lt150 = sub(C, e, const_bits(150, 8), 8)[1]
    keep = fp.shl(C, [ONE] * 23, sub(C, const_bits(150, 8), e, 8)[0][:5])
    frac = or_reduce(C, [C.AND(b, NOT(k)) for b, k in zip(m, keep)])
    trunc = [C.AND(b, k) for b, k in zip(m, keep)] + e
    up = add(C, [OR(C, b, NOT(k)) for b, k in zip(m, keep)] + e, [ONE], width=31)
    reg = mux(C, C.AND(NOT(s), frac), up, trunc)
    one = C.AND(NOT(s), or_reduce(C, e))
    small = [one if b.c else ZERO for b in const_bits(0x3F800000, 31)]
    out = mux(C, lt127, small, mux(C, lt150, reg, list(x[:31]))) + [s]
    return mux(C, nan, const_bits(fp.F32_NAN_PTX, 32), out)


F32SquareRoot = _scalar("F32SquareRoot", _square_root, _X, F32,
                        "sqrt.rn.f32: nearest even, subnormals kept, sqrt(-0) = -0; a NaN or negative nonzero x 0x7FC00000")
F32CeilingFlushToZero = _scalar("F32CeilingFlushToZero", _ceiling_ftz, _X, F32, "cvt.rpi.ftz.f32.f32, a NaN 0x7FFFFFFF")
F32RoundToInteger = _scalar("F32RoundToInteger", I8.f32_rint, _X, F32, "rint: the nearest integer, ties to even, a NaN quieted")
F32Exponential = _scalar("F32Exponential", exp_rn, _X, F32, "RN(exp(x)), correctly rounded, subnormals kept, NaN 0x7FC00000")
F32Logarithm = _scalar("F32Logarithm", log_rn, _X, F32, "RN(ln(x)), correctly rounded; x < 0 and NaN 0x7FC00000")
F32HyperbolicTangent = _scalar("F32HyperbolicTangent", lambda C, x: tanh_f32(C, x, *TANH_FN), _X, F32,
                               "RN(tanh(x)) by fixed-point exp and division, NaN 0x7FC00000")
Bf16HyperbolicTangent = _scalar("Bf16HyperbolicTangent", tanh_bf16, (("x", BF16),), BF16,
                                "bf16(RN32(tanh(f32(x)))), NaN 0x7FFF")


# --- conversions --------------------------------------------------------------------------------------------------------------

#: the five right shifts of `_truncate_low_byte`: (shift, bits kept)
_STAGES = ((16, 23), (8, 15), (4, 11), (2, 9), (1, 8))


def _shift_stage(C, r, w, sh, keep):
    """``mux(r, w >> sh, w)`` to ``keep`` bits, each AND of r made once."""
    ands = {}
    out = []
    for i in range(keep):
        v = (w[i + sh] if i + sh < len(w) else ZERO) ^ w[i]
        if v.key() not in ands:
            ands[v.key()] = C.AND(r, v)
        out.append(w[i] ^ ands[v.key()])
    return out


def _and_chain(C, bits):
    out = bits[0]
    for b in bits[1:]:
        out = C.AND(out, b)
    return out


def _truncate_low_byte(C, x):
    """With k = e - 127, x < 2^32 iff k < 32, and the truncation is (1.m << 8) >> (31 - k); 0xFF from k >= 32 (+inf too), 0 for
    a NaN, a negative or k < 0."""
    m, e, s = x[:23], x[23:31], x[31]
    k, below = sub(C, e, const_bits(127, 8), 8)
    big = C.AND(NOT(below), or_reduce(C, k[5:]))
    nan = C.AND(_and_chain(C, e), or_reduce(C, m))
    w = [ZERO] * 8 + list(m) + [ONE]
    for (sh, keep), r in zip(_STAGES, (NOT(k[4]), NOT(k[3]), NOT(k[2]), NOT(k[1]), NOT(k[0]))):
        w = _shift_stage(C, r, w, sh, keep)
    ok = C.AND(NOT(s), NOT(nan))
    sat, fits = C.AND(ok, big), C.AND(ok, C.AND(NOT(below), NOT(big)))
    return [sat ^ C.AND(fits, b) for b in w[:8]]


def _to_i64(C, x):
    """For 1 <= |x| < 2^63 the significand shifted left by e - 127 and negated with x's sign; from 2^63 up INT64_MAX or
    INT64_MIN by the sign; below 1 zero; a NaN zero."""
    e, s = x[23:31], x[31]
    k, small = sub(C, e, const_bits(127, 8), 8)
    _, fits = sub(C, e, const_bits(190, 8), 8)
    mag = [C.AND(NOT(small), b) for b in shl_window(C, list(x[:23]) + [ONE], k[:6], 23, 86)]
    val = add(C, [b ^ s for b in mag + [ZERO]], [], cin=s, width=64)
    nan = C.AND(and_reduce(C, e), or_reduce(C, x[:23]))
    return [C.AND(NOT(nan), b) for b in mux(C, fits, val, [NOT(s)] * 63 + [s])]


def _f16_to_f32(C, h):
    """``sig 2^(e_eff - 25)`` is ``sig 2^(E - 127 - 10)`` at E = e_eff + 112; an infinity keeps its sign, a NaN is 0x7FFFFFFF."""
    H = fp.unpack_fp(C, h, 5, 10)
    E = add(C, list(H.e_eff) + [ZERO] * 4, const_bits(112, 9), width=9)
    word = fp.round_f32(C, H.s, E, 0, H.sig, H.s, underflow=False)
    word = mux(C, H.inf, const_bits(0x7F800000, 31) + [H.s], word)
    return mux(C, H.nan, fp.f32_const(fp.F32_NAN_PTX), word)


def _f32_to_f16(C, x):
    """``sig 2^(e_eff - 150)`` is ``sig 2^(E - 15 - 23)`` at E = e_eff - 112, rounded at f16 (subnormals kept, overflow to
    infinity); an infinity keeps its sign, a NaN is 0x7FFF."""
    X = fp.unpack(C, x)
    word = fp.round_fp(C, X.s, list(X.e_eff) + [ZERO], 112, X.sig, X.s, 5, 10, underflow=True)
    word = mux(C, X.inf, const_bits(0x7C00, 15) + [X.s], word)
    return mux(C, X.nan, const_bits(F16_NAN, 16), word)


#: |x| from which RN to bf16 is infinite, and the largest finite bf16 magnitude
_BF16_OVERFLOW, _BF16_MAX = 0x7F7F8000, 0x7F7F


def _narrow_bf16(C, S, x):
    r = fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)
    if not S.SATURATE:
        return r
    _, below = sub(C, list(x[:31]), const_bits(_BF16_OVERFLOW, 31), 31)
    _, finite = sub(C, list(x[:31]), const_bits(fp.F32_INF + 1, 31), 31)
    return mux(C, C.AND(NOT(below), finite), const_bits(_BF16_MAX, 15) + [x[31]], r)


def _e8m0_cuda(C, x):
    """__nv_cvt_e8m0_to_bf16raw: x << 7, with 0xFF to 0x7FFF and 0 to 0x0040."""
    nan, nonzero = _all_any(C, x)
    return [nan] * 6 + [nan ^ NOT(nonzero)] + list(x) + [ZERO]


#: the routines of `E8m0WidenToBf16`
E8M0_ROUTINES = {"cuda": _e8m0_cuda, "shift": lambda C, x: [ZERO] * 7 + list(x) + [ZERO]}


def _e8m0(C, S, x):
    if S.ROUTINE not in E8M0_ROUTINES:
        raise ValueError(f"ROUTINE={S.ROUTINE!r}: one of {sorted(E8M0_ROUTINES)}")
    return E8M0_ROUTINES[S.ROUTINE](C, x)


def _order_key(C, x):
    nan = fp.unpack(C, x).nan
    key = [b ^ x[31] for b in x[:31]] + [NOT(x[31])]
    return [OR(C, nan, k) for k in key]


F32ToS8Truncate = _scalar("F32ToS8Truncate", I8.f32_to_s8_rzi, _X, U8,
                          "cvt.rzi.s8.f32: toward zero, 127 or -128 from 128 up by the sign, a NaN 0")
F32ToI64Truncate = _scalar("F32ToI64Truncate", _to_i64, _X, I64, "cvt.rzi.s64.f32: toward zero, saturating, a NaN 0")
F32ToU32TruncateLowByte = _scalar("F32ToU32TruncateLowByte", _truncate_low_byte, _X, U8,
                                  "the low byte of x truncated to a u32, 0xFF where it saturates, 0 for a NaN or below 1")
F64ToU32RoundSaturate = _scalar("F64ToU32RoundSaturate", I8.f64_to_u32_rni_sat, (("x", F64),), U32,
                                "cvt.rni.sat.u32.f64: nearest even, saturated at 2^32 - 1; a negative x or a NaN 0")
F16WidenToF32 = _scalar("F16WidenToF32", _f16_to_f32, (("h", F16),), F32, "__half2float, a NaN 0x7FFFFFFF")
F32NarrowToF16 = _scalar("F32NarrowToF16", _f32_to_f16, _X, F16, "cvt.rn.f16.f32, a NaN 0x7FFF")
F32NarrowToBf16 = EW.specialized("F32NarrowToBf16", 1, ["SATURATE"], lambda S: lambda C, x: _narrow_bf16(C, S, x),
                                 lambda S: (_X, BF16),
                                 doc="cvt.rn.bf16.f32 (F2FP.BF16.F32), a NaN 0x7FFF; under SATURATE a result of +-inf is "
                                     "+-0x7F7F")
E8m0WidenToBf16 = part("E8m0WidenToBf16", ("ROUTINE",), lambda S: ((("x", E8M0),), BF16), _e8m0,
                       "the bf16 of a ue8m0 scale: x << 7 (``shift``), or with 0xFF to 0x7FFF and 0 to 0x0040 (``cuda``)")
F32ToOrderKey = _scalar("F32ToOrderKey", _order_key, _X, U32,
                        "the radix-sort key: the low 31 bits XOR the sign, the top bit its complement; a NaN all ones")
F32FromOrderKey = _scalar("F32FromOrderKey", lambda C, k: [b ^ NOT(k[31]) for b in k[:31]] + [NOT(k[31])], (("k", U32),), F32,
                          "the f32 of a radix-sort key")
PowerOfTwoCeiling = flat("PowerOfTwoCeiling", 1, [], lambda S: ((("y", F32),), F32), _power_of_two_ceiling_body, None)
PowerOfTwoCeiling.doc = ("the power of two at or above max(|y|, 1e-10): (bits(m) + 0x7FFFFF) & 0xFF800000, +inf for +inf, "
                         "a NaN y 2^-33, fmaxf's 1e-10")
PowerOfTwoCeilingExponent = _scalar("PowerOfTwoCeilingExponent",
                                    lambda C, s: add(C, list(s), const_bits(0x7FFFFF, 32), width=32)[23:31], (("s", F32),), U8,
                                    "the exponent byte of the power of two at or above a positive s: bits 23..30 of "
                                    "bits(s) + 0x7FFFFF")
Bf16IsNotANumber = CompositeDefinition("Bf16IsNotANumber", 1, (), lambda S: ((("x", BF16),), BIT),
                                       lambda B, S, x: lift_body(bind(_bf16_is_nan_words))(B, S, x),
                                       doc="1 iff x is a bf16 NaN: neither below +inf nor above -inf",
                                       conformance="exact-model-tested")
