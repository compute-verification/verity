"""The bit-array port types of the Boolean Definitions, and the constant bits of one body."""
from __future__ import annotations

from verity.circuits import boolean as BL
from verity.circuits.refs import Coll, Explicit, broadcast
from verity.circuits.types import Array

__all__ = ["BF16", "BIT", "Bits", "E8", "F32", "F64", "I32", "I64", "U8"]

BIT = BL.BIT
U8 = E8 = Array(8, BIT)
BF16 = Array(16, BIT)
F32 = I32 = Array(32, BIT)
F64 = I64 = Array(64, BIT)


class Bits:
    """The constant bits of one body, each called once, and words written with them."""

    def __init__(self, B):
        self.B, self.refs = B, {}

    def bit(self, b: int) -> tuple[str, int, int]:
        if b not in self.refs:
            self.refs[b] = self.B.call(BL.constant(b)).refs[0]
        return self.refs[b]

    def word(self, value: int, width: int) -> Coll:
        return Coll(Array(width, BIT), Explicit(tuple(self.bit((value >> i) & 1) for i in range(width))))

    def zeros(self, t) -> Coll:
        """A zero of type ``t``: the zero bit, broadcast, so its description is O(1) however many words it fills."""
        return Coll(t, broadcast(*self.bit(0), t.leaves))
