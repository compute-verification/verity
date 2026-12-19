"""The integer and bit-word scalar routines: one Boolean Definition per function, each word LSB first, a one-bit port a bit.

    BitwiseXor_v1{W}, BitwiseXor3_v1{W}, BitwiseAnd_v1{W}   (a, b[, c]: W bits) -> W bits
    BitwiseSelect_v1{W}                         (c: bit, a, b: W bits) -> W bits          c ? a : b
    IntegerAdd_v1{W}, IntegerSubtract_v1{W}, IntegerMultiply_v1{W}   (a, b: W bits) -> W bits, modulo 2^W
    SignedDivide_v1{W}, SignedRemainder_v1{W}   (a, b: W bits) -> W bits      C's / and %; a zero divisor's quotient -1
    SignedLessOrEqual_v1{W}                     (a, b: W bits) -> bit
    UnsignedGreaterOrEqual_v1{W}                (a, b: W bits) -> bit
    ShiftLeft_v1{W}, ArithmeticShiftRight_v1{W} (a, b: W bits) -> W bits      by b; past W - 1 by W - 1
    SignedToF32_v1{W}                           (a: W bits) -> f32                        cvt.rn.f32.sW
    ZeroExtend_v1{FROM, TO}, Truncate_v1{FROM, TO}, SignedNarrow_v1{FROM, TO}
    PackBytes_v1                                (a, b, c, d: u8) -> u32                   a's bits low
    TableIndex_v1                               (d, a: 32 bits) -> u8                     min(255, (max(d, 0) a) >> 32)

The reference is `int_reference`.
"""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, OR, ZERO, add, const_bits, multiply, mux, or_reduce, shr, sub
from verity.circuits.boolean.trace import part
from verity.circuits.ops.boolean import int8 as I8
from verity.circuits.ops.boolean.scalar import gt_u
from verity.circuits.silicon import fp
from verity.circuits.types import Array

__all__ = ["ArithmeticShiftRight", "BitwiseAnd", "BitwiseSelect", "BitwiseXor", "BitwiseXor3", "IntegerAdd", "IntegerMultiply",
           "IntegerSubtract", "PackBytes", "ShiftLeft", "SignedDivide", "SignedLessOrEqual", "SignedNarrow", "SignedRemainder",
           "SignedToF32", "TableIndex", "Truncate", "UnsignedGreaterOrEqual", "ZeroExtend"]

BIT = BL.BIT


def word(w: int):
    """The port type of a w-bit word: a bit for w = 1."""
    return BIT if w == 1 else Array(w, BIT)


def _binary(S, ret=None):
    return (("a", word(S.W)), ("b", word(S.W))), word(S.W) if ret is None else ret


def _op(name: str, build, doc: str, signature=_binary, statics=("W",)):
    return part(name, statics, signature, build, doc)


def _neg_if(C, c, w):
    return add(C, [b ^ c for b in w], [c], width=len(w))


def _divide(C, a, b):
    """|a| / |b| by restoring division, the quotient negated when the signs differ and the remainder when a is negative."""
    n = len(a)
    sa, sb = a[n - 1], b[n - 1]
    ua, ub = _neg_if(C, sa, a), _neg_if(C, sb, b)
    r, q = [ZERO] * n, [ZERO] * n
    for i in reversed(range(n)):
        r = [ua[i]] + r[:n - 1]
        d, borrow = sub(C, r, ub, n)
        q[i] = NOT(borrow)
        r = mux(C, q[i], d, r)
    zero = NOT(or_reduce(C, b))
    q = _neg_if(C, sa ^ sb, q)
    return [x ^ C.AND(zero, NOT(x)) for x in q], _neg_if(C, sa, r)


def _flip(x):
    return list(x[:-1]) + [NOT(x[-1])]


def _shift_bits(S) -> int:
    k = S.W.bit_length() - 1
    if 1 << k != S.W:
        raise ValueError(f"W={S.W}: a shift's width is a power of two")
    return k


def _shift_left(C, S, a, b):
    k = _shift_bits(S)
    return shr(C, list(a)[::-1], b[:k], zero_if=or_reduce(C, b[k:]))[::-1]


def _shift_right(C, S, a, b):
    k = _shift_bits(S)
    big = or_reduce(C, b[k:])
    s = a[S.W - 1]
    return [y ^ s for y in shr(C, [x ^ s for x in a], [OR(C, big, j) for j in b[:k]])]


def _to_f32(C, S, a):
    """|a| (2^(W-1) for the minimum) rounded to f32 at exponent W - 1 + 127, the sign a's; 0 is +0."""
    s = a[S.W - 1]
    mag = add(C, [b ^ s for b in a], [], cin=s, width=S.W) if S.W == 8 else fp.neg_if(C, list(a), s)
    return fp.round_f32(C, s, const_bits(S.W - 1 + 127, 9), 0, mag, ZERO, underflow=False)


def _widths(S):
    return (("t", word(S.FROM)),), word(S.TO)


def _signed_narrow(C, S, t):
    """t when it fits in TO bits (bits TO-1 .. FROM-1 all equal), else the minimum, 1 << (TO - 1)."""
    fits = NOT(or_reduce(C, [b ^ t[S.TO - 1] for b in t[S.TO:]]))
    return mux(C, fits, list(t[:S.TO]), const_bits(1 << S.TO - 1, S.TO))


BitwiseXor = _op("BitwiseXor", lambda C, S, a, b: [x ^ y for x, y in zip(a, b)], "a XOR b")
BitwiseXor3 = _op("BitwiseXor3", lambda C, S, a, b, c: [x ^ y ^ z for x, y, z in zip(a, b, c)], "a XOR b XOR c",
           lambda S: ((("a", word(S.W)), ("b", word(S.W)), ("c", word(S.W))), word(S.W)))
BitwiseAnd = _op("BitwiseAnd", lambda C, S, a, b: [C.AND(x, y) for x, y in zip(a, b)], "a AND b")
BitwiseSelect = _op("BitwiseSelect", lambda C, S, c, a, b: mux(C, c[0], a, b), "c ? a : b, one AND per bit",
             lambda S: ((("c", BIT), ("a", word(S.W)), ("b", word(S.W))), word(S.W)))
IntegerAdd = _op("IntegerAdd", lambda C, S, a, b: add(C, a, b, width=S.W), "a + b modulo 2^W")
IntegerSubtract = _op("IntegerSubtract", lambda C, S, a, b: sub(C, a, b, S.W)[0], "a - b modulo 2^W")
IntegerMultiply = _op("IntegerMultiply", lambda C, S, a, b: multiply(C, a, b)[:S.W], "the low W bits of a * b (mul.lo)")
SignedDivide = _op("SignedDivide", lambda C, S, a, b: _divide(C, a, b)[0],
                   "div.sW: the quotient toward zero; a zero divisor's quotient -1")
SignedRemainder = _op("SignedRemainder", lambda C, S, a, b: _divide(C, a, b)[1],
                      "rem.sW: the remainder with a's sign; a zero divisor's remainder a")
SignedLessOrEqual = _op("SignedLessOrEqual", lambda C, S, a, b: [NOT(gt_u(C, _flip(a), _flip(b)))], "signed a <= b",
                        lambda S: _binary(S, BIT))
UnsignedGreaterOrEqual = _op("UnsignedGreaterOrEqual", lambda C, S, a, b: [NOT(sub(C, a, b, S.W)[1])],
                             "setp.ge.uW: not the borrow of a - b", lambda S: _binary(S, BIT))
ShiftLeft = _op("ShiftLeft", _shift_left, "a << b, zero when b < 0 or b >= W")
ArithmeticShiftRight = _op("ArithmeticShiftRight", _shift_right, "a >> b with a's sign shifted in, by W - 1 when b < 0 or b >= W")
SignedToF32 = _op("SignedToF32", _to_f32, "cvt.rn.f32.sW: the nearest f32 to the signed word a",
                  lambda S: ((("a", word(S.W)),), Array(32, BIT)))
ZeroExtend = _op("ZeroExtend", lambda C, S, t: [*t, *const_bits(0, S.TO - S.FROM)], "t zero-extended to TO bits",
                 _widths, ("FROM", "TO"))
Truncate = _op("Truncate", lambda C, S, t: list(t[:S.TO]), "the low TO bits of t", _widths, ("FROM", "TO"))
SignedNarrow = _op("SignedNarrow", _signed_narrow, "t when -2^(TO-1) <= t < 2^(TO-1), else -2^(TO-1)", _widths,
                   ("FROM", "TO"))
PackBytes = _op("PackBytes", lambda C, S, a, b, c, d: [*a, *b, *c, *d], "four bytes as one little-endian 32-bit word",
                lambda S: (tuple((n, Array(8, BIT)) for n in "abcd"), Array(32, BIT)), ())
TableIndex = _op("TableIndex", lambda C, S, d, a: I8.lut_index(C, d, a),
                 "the index max(d, 0) * a >> 32 into a 256-entry table, saturated at 255",
                 lambda S: ((("d", Array(32, BIT)), ("a", Array(32, BIT))), Array(8, BIT)), ())
