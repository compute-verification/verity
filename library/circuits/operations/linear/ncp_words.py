"""The word primitives of PoUW's int7 quantized linear row: the row maximum, the clamp to int7 and the exact dot step."""
from __future__ import annotations

import math
import struct

from verity.circuits.types import Array, Value

from operations.unregistered import PrimitiveDefinition

__all__ = ["NcpAbsMax", "NcpDot16I7", "NcpRneClampI7"]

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
