"""The word primitives of PoUW's int7 quantized linear row, the row maximum, the clamp to int7 and the exact dot step, each
with its Boolean Definition (`_v2`)."""
from __future__ import annotations

import math
import struct

from verity.circuits import boolean as BL
from verity.circuits.boolean.forms import NOT, ONE, OR, ZERO, add, and_reduce, const_bits, mux, or_reduce, sub
from verity.circuits.boolean.trace import definition
from verity.circuits.ops.boolean.words import sum_mod
from verity.circuits.types import Array, Value

from operations.unregistered import PrimitiveDefinition

__all__ = ["ON_BITS", "NcpAbsMax", "NcpDot16I7", "NcpRneClampI7"]

F32, I7 = Value(32), Value(7)
M32 = (1 << 32) - 1


def _abs_max(m: int, x: int) -> int:
    """max(m, |x|) on encodings, compared as unsigned words: the order of non-negative f32 values, subnormals kept."""
    a = x & 0x7FFFFFFF
    return a if a > (m & M32) else m & M32


def _clamp(q: int) -> int:
    """clamp(RNE(q), -63, 63) as an int7 encoding; a NaN is 0."""
    v = struct.unpack("<f", struct.pack("<I", q & M32))[0]
    if math.isnan(v):
        return 0
    r = 63 if v >= 63.5 else -63 if v <= -63.5 else round(v)
    return max(-63, min(63, int(r))) & 0x7F


def _signed(v: int) -> int:
    v &= 0x7F
    return v - 0x80 if v >> 6 else v


def _dot(acc: int, *ab: int) -> int:
    """acc + the sum of a_i b_i over 16 int7 products, mod 2^32."""
    return (acc + sum(_signed(x) * _signed(y) for x, y in zip(ab[:16], ab[16:]))) & M32


NcpAbsMax = PrimitiveDefinition("NcpAbsMax", 1, (("m", F32), ("x", F32)), F32, _abs_max, doc=_abs_max.__doc__,
                                conformance="protocol-defined")
NcpRneClampI7 = PrimitiveDefinition("NcpRneClampI7", 1, (("q", F32),), I7, _clamp, doc=_clamp.__doc__,
                                    conformance="protocol-defined")
NcpDot16I7 = PrimitiveDefinition("NcpDot16I7", 1, (("acc", Value(32)), ("a", Array(16, I7)), ("b", Array(16, I7))), Value(32), _dot,
                                 doc=_dot.__doc__, conformance="protocol-defined")

_F32 = Array(32, BL.BIT)
_I7 = Array(7, BL.BIT)


def _abs_max_gates(C, m, x):
    a = list(x[:31]) + [ZERO]
    return mux(C, sub(C, m, a, 32)[1], a, m)


def _clamp_gates(C, q):
    """|q| rounded to nearest even at each exponent where it is in [0.5, 64), a one-hot select over those seven; 63 from 63.5
    up; 0 for a NaN; then the sign in two's complement."""
    man, exp, sign = list(q[:23]), list(q[23:31]), q[31]
    below = [man[0]]
    for b in man[1:]:
        below.append(OR(C, below[-1], b))
    mag = [ZERO] * 6
    for k in range(-1, 6):
        if k < 0:
            whole, r, s = [], ONE, below[22]
        else:
            whole, r, s = man[23 - k:] + [ONE], man[22 - k], below[21 - k]
        up = C.AND(r, OR(C, s, whole[0] if whole else ZERO))
        hit = and_reduce(C, [b if (127 + k) >> i & 1 else NOT(b) for i, b in enumerate(exp)])
        mag = [y ^ C.AND(hit, v) for y, v in zip(mag, add(C, whole, [up], width=6))]
    clamp = NOT(sub(C, list(q[:31]), const_bits(0x427E0000, 31), 31)[1])
    keep = NOT(C.AND(and_reduce(C, exp), or_reduce(C, man)))
    mag = [C.AND(keep, OR(C, clamp, b)) for b in mag]
    return add(C, [b ^ sign for b in mag] + [sign], [sign], width=7)


def _dot_gates(C, acc, *ab):
    """Every partial product in its column, a product with one sign bit complemented and the complements' constant added."""
    cols = [[w] for w in acc]
    k = 0
    for x, y in zip(ab[:16], ab[16:]):
        for i in range(7):
            for j in range(7):
                p = C.AND(x[i], y[j])
                if (i == 6) != (j == 6):
                    cols[i + j].append(NOT(p))
                    k -= 1 << (i + j)
                else:
                    cols[i + j].append(p)
    for i in range(32):
        if k % (1 << 32) >> i & 1:
            cols[i].append(ONE)
    return sum_mod(C, cols, 32)


#: word primitive id -> its Boolean Definition
ON_BITS = {
    NcpAbsMax.id: definition("NcpAbsMax", 2, _abs_max_gates, (("m", _F32), ("x", _F32)), _F32, register=False),
    NcpRneClampI7.id: definition("NcpRneClampI7", 2, _clamp_gates, (("q", _F32),), _I7, register=False),
    NcpDot16I7.id: definition("NcpDot16I7", 2, _dot_gates, (("acc", _F32), ("a", Array(16, _I7)), ("b", Array(16, _I7))), _F32,
                              register=False),
}
