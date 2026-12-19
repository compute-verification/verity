"""The floating-point scalar arithmetic, comparisons and conversions: one Definition per function and format.

    SubtractF32_v1{nan}                         (a, b: f32) -> f32               RN(a - b), subnormals kept
    FmaF32_v1{routine, nan}                     (a, b, c: f32) -> f32            a * b + c rounded once: round_down (fma.rm)
    AddZeroF32_v1                               (x: f32) -> f32                  x + +0, a NaN the primitive's word
    MulConstantF32_v1{constant, flush_to_zero}  (x: f32) -> f32                  RN(x * constant), the f32 word folded
    MulWideF32_v1                               (a, b: f32) -> f64               the exact product as an f64
    MulF64_v1                                   (a, b: f64) -> f64               RN(a * b), subnormals kept
    DivisionScaleF32_v1                         (a, b: f32) -> f32               div.full.f32's scaling of a by b's range
    GreaterThanF32_v1                           (a, b: f32) -> bit               a > b, NaN false, +0 == -0
    GreaterOrEqualUnorderedF32_v1               (a, b: f32) -> bit               setp.geu.f32
    LessThanF32_v1{flush_to_zero}               (a, b: f32) -> bit               setp.lt(.ftz).f32
    CompareZeroF32_v1{comparison, flush_to_zero}  (x: f32) -> bit                setp.ne / setp.gt (.ftz).f32 x, 0
    MaxF32_v1                                   (a, b: f32) -> f32               NaN-propagating max, a on a tie
    SqrtF32_v1                                  (x: f32) -> f32                  sqrt.rn.f32, NaN 0x7FC00000
    CeilF32_v1{flush_to_zero}                   (x: f32) -> f32                  cvt.rpi(.ftz).f32.f32
    RintF32_v1                                  (x: f32) -> f32                  the nearest integer, ties to even
    ConvertF32ToS8_v1{routine}                  (x: f32) -> s8                   toward_zero, saturating
    ConvertF32ToI64_v1{routine}                 (x: f32) -> s64                  toward_zero, saturating
    ConvertF32ToU32LowByte_v1{routine}          (x: f32) -> u8                   toward_zero: the low byte, 0xFF saturated
    ConvertF64ToU32_v1{routine}                 (x: f64) -> u32                  nearest_even_saturate
    ConvertF16ToF32_v1                          (h: f16) -> f32
    ConvertF32ToF16_v1{routine}                 (x: f32) -> f16                  nearest_even
    ConvertF32ToBf16_v1{routine}                (x: f32) -> bf16                 nearest_even, nearest_even_saturate; NaN 0x7FFF
    ConvertE8m0ToBf16_v1{routine}               (x: e8m0) -> bf16                cuda (__nv_cvt_e8m0_to_bf16raw), shift
    ConvertF32ToOrderKey_v1, ConvertOrderKeyToF32_v1   (x: f32) -> u32, (k: u32) -> f32   the radix-sort key and back
    PowerOfTwoCeilF32_v1                        (y: f32) -> f32                  the power of two at or above max(|y|, 1e-10)
    PowerOfTwoCeilExponentF32_v1                (s: f32) -> u8                   bits 23..30 of bits(s) + 0x7FFFFF
    IsNanBf16_v1                                (x: bf16) -> bit                 its word body on bits
    WarpReduceF32_v1{operation}                 (v: 32 f32) -> f32               lane 0 after shfl_down 16 .. 1: add, max

`WarpReduceF32_v1` is ``cuda_utils::WarpReduce`` at lane 0, ``s_l = op(s_l, s_{l+h})`` for h = 16 .. 1: ``operation`` "add"
is FADD (a NaN 0x7FFFFFFF), "max" is ``a < b ? b : a`` with a the lane's own (NaN compares false, +0 and -0 equal, so both
keep a). ``nan`` names the word a NaN result takes: canonical 0x7FC00000, gpu 0x7FFFFFFF. ``flush_to_zero`` True is the one form
each routine that takes it has. The reference is `float_reference`.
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
from verity.circuits.defs import bind
from verity.circuits.ops import fp32 as W
from verity.circuits.ops.boolean import attention as BA
from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.ops.boolean import int8 as I8
from verity.circuits.ops.boolean import mufu as BM
from verity.circuits.ops.boolean import scalar as SC
from verity.circuits.ops.boolean.scalar import f32_key as _key
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.ops.boolean.softmax import f32_gt
from verity.circuits.ops.boolean.sqrt import f32_sqrt_rn
from verity.circuits.ops.boolean.versions import boolean_version
from verity.circuits.ops.prims import const
from verity.circuits.ops.scalar import Bf16GtStrict, BitNot, BitOr
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.math.bits import Bits
from operations.math.int import BitwiseAnd
from operations.math.routines import body, build, choose, gates, routines
from operations.replay import replayed

__all__ = ["AddZeroF32", "BF16_ROUTINES", "COMPARISONS", "CeilF32", "CompareZeroF32", "ConvertE8m0ToBf16", "ConvertF16ToF32",
           "ConvertF32ToBf16", "ConvertF32ToF16", "ConvertF32ToI64", "ConvertF32ToOrderKey", "ConvertF32ToS8",
           "ConvertF32ToU32LowByte", "ConvertF64ToU32", "ConvertOrderKeyToF32", "DivisionScaleF32", "E8M0_ROUTINES", "FLUSH",
           "FmaF32", "GreaterOrEqualUnorderedF32", "GreaterThanF32", "IsNanBf16", "LessThanF32", "MaxF32", "MulConstantF32",
           "MulF64", "MulWideF32", "NANS", "PowerOfTwoCeilExponentF32", "PowerOfTwoCeilF32", "RintF32", "SqrtF32",
           "SubtractF32", "WARP_OPERATIONS", "WarpReduceF32", "fmaxf", "nan_bit", "row_sum", "unsigned_less",
           "zero_merged_key"]

BIT = BL.BIT
U8 = E8M0 = Array(8, BIT)
F16 = BF16 = Array(16, BIT)
F32 = U32 = Array(32, BIT)
F64 = I64 = Array(64, BIT)
_X = (("x", F32),)
_AB = (("a", F32), ("b", F32))
F16_NAN = 0x7FFF

#: the word each ``nan`` value gives a NaN result
NANS = {"canonical": fp.F32_QNAN, "gpu": fp.F32_NAN_PTX}
#: the one ``flush_to_zero`` form the flushing routines have
FLUSH = {True: True}


def _plain(name: str, statics, signature, f, doc: str):
    """``name`` of the one build routine ``f(C, S, *elements)``."""
    return routines(name, statics, signature, lambda S: build(f), doc)


def _sig(params, ret):
    return lambda S: (params, ret)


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


def _normal(C, x):
    """x is neither a zero nor a subnormal nor a NaN."""
    e = list(x[23:31])
    return C.AND(or_reduce(C, e), NOT(C.AND(and_reduce(C, e), or_reduce(C, x[:23]))))


def _maximum(C, a, b):
    na, ka = _key(C, a)
    nb, kb = _key(C, b)
    r = mux(C, gt_u(C, kb, ka), list(b), list(a))
    return mux(C, NOT(C.AND(NOT(na), NOT(nb))), const_bits(fp.F32_QNAN, 32), r)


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


def _multiply_constant(S):
    k = const_bits(S.constant, 32)
    if S.flush_to_zero:
        return lambda C, x: BA.F32MulFtz.build(C, x, k)
    return lambda C, x: fp.f32_mul(C, x, k)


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


def _e8m0_cuda(C, x):
    """__nv_cvt_e8m0_to_bf16raw: x << 7, with 0xFF to 0x7FFF and 0 to 0x0040."""
    nan, nonzero = _all_any(C, x)
    return [nan] * 6 + [nan ^ NOT(nonzero)] + list(x) + [ZERO]


def _order_key(C, x):
    nan = fp.unpack(C, x).nan
    key = [b ^ x[31] for b in x[:31]] + [NOT(x[31])]
    return [OR(C, nan, k) for k in key]

def _power_of_two_ceil_body(B, S, y):
    """Adding the mantissa mask carries into the exponent unless the mantissa is zero; the mask then keeps the exponent."""
    c = Bits(B)
    m = B.call(SC.F32Fmaxf, B.call(SC.F32Fabs, y), c.word(W.bits_of(1e-10), 32))
    return B.call(bind(BitwiseAnd, width=32), B.call(EW.I32Add, m, c.word(0x007FFFFF, 32)), c.word(0xFF800000, 32))


def _is_nan_bf16(B, S, x):
    """A NaN on either side compares false, and every other word is above -inf or below +inf."""
    gt = boolean_version(Bf16GtStrict)
    below_inf = B.call(gt, B.call(boolean_version(const(16, 0x7F80))), x)
    above_neg_inf = B.call(gt, x, B.call(boolean_version(const(16, 0xFF80))))
    return B.call(boolean_version(BitNot), B.call(boolean_version(BitOr), below_inf, above_neg_inf))


#: `PowerOfTwoCeilF32`'s gates: its body over Boolean Definitions, compiled and replayed
_POWER_OF_TWO_CEIL = replayed(EW.on_bits("PowerOfTwoCeilF32", 1, (), _sig((("y", F32),), F32), _power_of_two_ceil_body, None,
                                         register=False), (), _sig((("y", F32),), F32))


def _narrow_bf16(S):
    if S.routine == "nearest_even":
        return lambda C, x: fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)

    def saturate(C, x):
        r = fp.f32_to_bf16(C, x, W.BF16_NAN_F2FP)
        _, below = sub(C, list(x[:31]), const_bits(_BF16_OVERFLOW, 31), 31)
        _, finite = sub(C, list(x[:31]), const_bits(fp.F32_INF + 1, 31), 31)
        return mux(C, C.AND(NOT(below), finite), const_bits(_BF16_MAX, 15) + [x[31]], r)
    return saturate


#: the comparisons with zero, each on a flushed x
COMPARISONS = {
    "not_equal": lambda C, x: [_normal(C, x)],
    "greater": lambda C, x: [C.AND(NOT(x[31]), _normal(C, x))],
}
#: the routines of `ConvertE8m0ToBf16`
E8M0_ROUTINES = {"cuda": _e8m0_cuda, "shift": lambda C, x: [ZERO] * 7 + list(x) + [ZERO]}
#: the routines of `ConvertF32ToBf16`
BF16_ROUTINES = ("nearest_even", "nearest_even_saturate")


def _flushed(f):
    return lambda C, S, *e: choose(S, "flush_to_zero", FLUSH) and f(C, *e)


def _rounding(value: str, f):
    """The one routine ``value``, computed by ``f(C, *elements)``."""
    return lambda S: build(choose(S, "routine", {value: lambda C, S, *e: f(C, *e)}))


# --- arithmetic -------------------------------------------------------------------------------------------------------------

SubtractF32 = _plain("SubtractF32", ("nan",), _sig(_AB, F32),
                     lambda C, S, a, b: fp.f32_sub(C, a, b, nan_word=choose(S, "nan", NANS)),
                     "FSUB: RN(a - b), IEEE zero signs, subnormals kept, every NaN result the word ``nan`` names")
FmaF32 = routines("FmaF32", ("routine", "nan"), _sig((("a", F32), ("b", F32), ("c", F32)), F32),
                  lambda S: build(choose(S, "routine", {"round_down": lambda C, S, a, b, c: fp.f32_fma(
                      C, a, b, c, rm=True, nan_word=choose(S, "nan", NANS))})),
                  "a * b + c rounded once (round_down: fma.rm.f32, toward -infinity), every NaN result the word ``nan`` names")
AddZeroF32 = routines("AddZeroF32", (), _sig(_X, F32),
                      lambda S: gates(lambda S: lambda C, x: fp.f32_add(C, x, fp.f32_const(0), ir_nan=True)),
                      "x + +0 (FADD), so -0 is +0; a NaN result the primitive's word", builder=False)
MulConstantF32 = routines("MulConstantF32", ("constant", "flush_to_zero"), _sig(_X, F32), lambda S: gates(_multiply_constant),
                          "RN(x * constant) for the f32 word constant, folded into the gates: FMUL, FMUL.FTZ under "
                          "flush_to_zero", builder=False)
MulWideF32 = _plain("MulWideF32", (), _sig(_AB, F64), lambda C, S, a, b: I8.f32_mul_wide(C, a, b),
                    "the 48-bit significand product of two f32s as an f64, exact and normal; zeros signed")
MulF64 = _plain("MulF64", (), _sig((("a", F64), ("b", F64)), F64), lambda C, S, a, b: I8.f64_mul(C, a, b),
                "RN(a * b) on f64 words, subnormals kept, overflow to infinity")
DivisionScaleF32 = _plain("DivisionScaleF32", (), _sig(_AB, F32), lambda C, S, a, b: BM.div_full_scale_a_gpu(C, a, b),
                          "div.full.f32's scaling of the numerator a by the range of b, each scaling's NaN 0x7FFFFFFF")

# --- comparison -------------------------------------------------------------------------------------------------------------

GreaterThanF32 = _plain("GreaterThanF32", (), _sig(_AB, BIT), lambda C, S, a, b: f32_gt(C, a, b),
                        "a > b on f32 words: a NaN compares false, +0 == -0")
GreaterOrEqualUnorderedF32 = _plain("GreaterOrEqualUnorderedF32", (), _sig(_AB, BIT), lambda C, S, a, b: _geu(C, a, b),
                                    "setp.geu.f32: not the ordered b > a, so a NaN on either side gives 1")
LessThanF32 = _plain("LessThanF32", ("flush_to_zero",), _sig(_AB, BIT), _flushed(_lt_ftz),
                     "setp.lt.ftz.f32: subnormals as zero, NaN false")
CompareZeroF32 = _plain("CompareZeroF32", ("comparison", "flush_to_zero"), _sig(_X, BIT),
                        lambda C, S, x: choose(S, "flush_to_zero", FLUSH) and choose(S, "comparison", COMPARISONS)(_Shared(C), x),
                        "setp.ne.ftz.f32 x, 0 or setp.gt.ftz.f32 x, 0 by ``comparison``: a subnormal is zero, NaN false")
MaxF32 = _plain("MaxF32", (), _sig(_AB, F32), lambda C, S, a, b: _maximum(C, a, b),
                "max(a, b): a NaN on either side 0x7FC00000, a on a tie (+0 == -0)")

# --- roots and rounding -----------------------------------------------------------------------------------------------------

SqrtF32 = _plain("SqrtF32", (), _sig(_X, F32), lambda C, S, x: _square_root(C, x),
                 "sqrt.rn.f32: nearest even, subnormals kept, sqrt(-0) = -0; a NaN or negative nonzero x 0x7FC00000")
CeilF32 = _plain("CeilF32", ("flush_to_zero",), _sig(_X, F32), _flushed(_ceiling_ftz), "cvt.rpi.ftz.f32.f32, a NaN 0x7FFFFFFF")
RintF32 = _plain("RintF32", (), _sig(_X, F32), lambda C, S, x: I8.f32_rint(C, x),
                 "rint: the nearest integer, ties to even, a NaN quieted")

# --- conversions --------------------------------------------------------------------------------------------------------------

ConvertF32ToS8 = routines("ConvertF32ToS8", ("routine",), _sig(_X, U8), _rounding("toward_zero", I8.f32_to_s8_rzi),
                          "cvt.rzi.s8.f32: toward zero, 127 or -128 from 128 up by the sign, a NaN 0")
ConvertF32ToI64 = routines("ConvertF32ToI64", ("routine",), _sig(_X, I64), _rounding("toward_zero", _to_i64),
                           "cvt.rzi.s64.f32: toward zero, saturating, a NaN 0")
ConvertF32ToU32LowByte = routines("ConvertF32ToU32LowByte", ("routine",), _sig(_X, U8),
                                  _rounding("toward_zero", _truncate_low_byte),
                                  "the low byte of x converted to a u32 toward zero, 0xFF where it saturates, 0 for a NaN or "
                                  "below 1")
ConvertF64ToU32 = routines("ConvertF64ToU32", ("routine",), _sig((("x", F64),), U32),
                           _rounding("nearest_even_saturate", I8.f64_to_u32_rni_sat),
                           "cvt.rni.sat.u32.f64: nearest even, saturated at 2^32 - 1; a negative x or a NaN 0")
ConvertF16ToF32 = _plain("ConvertF16ToF32", (), _sig((("h", F16),), F32), lambda C, S, h: _f16_to_f32(C, h),
                         "__half2float, exact; a NaN 0x7FFFFFFF")
ConvertF32ToF16 = routines("ConvertF32ToF16", ("routine",), _sig(_X, F16), _rounding("nearest_even", _f32_to_f16),
                           "cvt.rn.f16.f32, a NaN 0x7FFF")
ConvertF32ToBf16 = routines("ConvertF32ToBf16", ("routine",), _sig(_X, BF16),
                            lambda S: gates(_narrow_bf16) if S.routine in BF16_ROUTINES else choose(S, "routine", {}),
                            "cvt.rn.bf16.f32 (F2FP.BF16.F32), a NaN 0x7FFF; nearest_even_saturate (.satfinite) makes a "
                            "result of +-inf +-0x7F7F", builder=False)
ConvertE8m0ToBf16 = _plain("ConvertE8m0ToBf16", ("routine",), _sig((("x", E8M0),), BF16),
                           lambda C, S, x: choose(S, "routine", E8M0_ROUTINES)(C, x),
                           "the bf16 of a ue8m0 scale: x << 7 (shift), or with 0xFF to 0x7FFF and 0 to 0x0040 (cuda)")
ConvertF32ToOrderKey = _plain("ConvertF32ToOrderKey", (), _sig(_X, U32), lambda C, S, x: _order_key(C, x),
                              "the radix-sort key: the low 31 bits XOR the sign, the top bit its complement; a NaN all ones")
ConvertOrderKeyToF32 = _plain("ConvertOrderKeyToF32", (), _sig((("k", U32),), F32),
                              lambda C, S, k: [b ^ NOT(k[31]) for b in k[:31]] + [NOT(k[31])], "the f32 of a radix-sort key")
PowerOfTwoCeilF32 = routines("PowerOfTwoCeilF32", (), _sig((("y", F32),), F32), lambda S: gates(_POWER_OF_TWO_CEIL),
                             "the power of two at or above max(|y|, 1e-10): (bits(m) + 0x7FFFFF) & 0xFF800000, +inf for "
                             "+inf, a NaN y 2^-33, fmaxf's 1e-10", builder=False)
PowerOfTwoCeilExponentF32 = _plain("PowerOfTwoCeilExponentF32", (), _sig((("s", F32),), U8),
                                   lambda C, S, s: add(C, list(s), const_bits(0x7FFFFF, 32), width=32)[23:31],
                                   "the exponent byte of the power of two at or above a positive s: bits 23..30 of "
                                   "bits(s) + 0x7FFFFF")
IsNanBf16 = routines("IsNanBf16", (), _sig((("x", BF16),), BIT),
                     lambda S: body(_is_nan_bf16),
                     "1 iff x is a bf16 NaN: neither below +inf nor above -inf", builder=False)


# --- a warp's reduction ---------------------------------------------------------------------------------------------------------

WARP_OPERATIONS = {
    "add": lambda C, a, b: fp.f32_add(C, a, b, nan_word=fp.F32_NAN_PTX),
    "max": lambda C, a, b: mux(C, f32_gt(C, b, a)[0], b, a),
}


def _warp_reduce(C, S, *v):
    op = choose(S, "operation", WARP_OPERATIONS)
    v = list(v)
    while len(v) > 1:
        h = len(v) // 2
        v = [op(C, v[lane], v[lane + h]) for lane in range(h)]
    return v[0]


def row_sum(C, p, lanes: int):
    """``Reduce.cuh``'s vectorized sum of the f32 words ``p`` (a multiple of 4) at ``lanes`` threads, from +0: each lane sums
    its vectors of 4 component-wise, then its components, and the lanes fold by halves; a NaN 0x7FFFFFFF."""
    def plus(a, b):
        return fp.f32_add(C, a, b, nan_word=fp.F32_NAN_PTX)
    sums = []
    for lane in range(lanes):
        acc = [fp.f32_const(0)] * 4
        for v in range(lane, len(p) // 4, lanes):
            acc = [plus(a, p[4 * v + i]) for i, a in enumerate(acc)]
        s = acc[0]
        for a in acc[1:]:
            s = plus(s, a)
        sums.append(s)
    off = lanes // 2
    while off:
        sums = [plus(sums[i], sums[i + off]) for i in range(off)]
        off //= 2
    return sums[0]


WarpReduceF32 = _plain("WarpReduceF32", ("operation",), _sig((("v", Array(32, F32)),), F32), _warp_reduce,
                       "cuda_utils::WarpReduce at lane 0: s_l = op(s_l, s_{l+h}) for h = 16 .. 1, op FADD or a < b ? b : a")


# --- fmaxf and the order it reads --------------------------------------------------------------------------------------------

def nan_bit(C, w):
    """w is an f32 NaN."""
    return C.AND(and_reduce(C, w[23:31]), or_reduce(C, w[:23]))


def zero_merged_key(C, w):
    """w's place in f32's order as an unsigned number, +0 and -0 at one place (a NaN's is no place)."""
    neg = C.AND(w[31], or_reduce(C, w[:31]))
    return [b ^ neg for b in w[:31]] + [NOT(neg)]


def unsigned_less(C, a, b, tie=ZERO):
    """``a < b`` as unsigned numbers, or ``a == b`` and ``tie``: the borrow of ``a - b - tie``."""
    return NOT(add(C, a, [NOT(x) for x in b], cin=NOT(tie), width=len(a), carry_out=True)[-1])


def fmaxf(C, a, b):
    """``fmaxf``: the larger by f32's order, +0 over -0; a NaN operand yields the other, two NaNs 0x7FFFFFFF."""
    na, nb = nan_bit(C, a), nan_bit(C, b)
    take_a = unsigned_less(C, zero_merged_key(C, b), zero_merged_key(C, a))
    zeros = C.AND(NOT(or_reduce(C, a[:31])), NOT(or_reduce(C, b[:31])))
    m = mux(C, take_a, a, b)
    m = m[:31] + [m[31] ^ C.AND(zeros, m[31] ^ C.AND(a[31], b[31]))]
    m = mux(C, nb, a, mux(C, na, b, m))
    return mux(C, C.AND(na, nb), const_bits(fp.F32_NAN_PTX, 32), m)
