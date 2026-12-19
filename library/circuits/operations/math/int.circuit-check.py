"""circuit-check's bindings of `operations.math.int`, at the widths the served routines use."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.math import int as I

    widths = {I.BitwiseXor: (1, 32), I.BitwiseXor3: (8, 16, 32), I.BitwiseAnd: (32, 64), I.BitwiseSelect: (1, 8, 64),
              I.IntegerAdd: (64,), I.IntegerSubtract: (32,), I.IntegerMultiply: (32,), I.SignedDivide: (32,),
              I.SignedRemainder: (32,), I.SignedLessOrEqual: (64,), I.UnsignedGreaterOrEqual: (32,), I.ShiftLeft: (64,),
              I.ArithmeticShiftRight: (64,), I.SignedToF32: (8, 32, 64)}
    return [bind(d, W=w) for d, ws in widths.items() for w in ws] + [
        bind(I.ZeroExtend, FROM=8, TO=16), bind(I.ZeroExtend, FROM=8, TO=64), bind(I.Truncate, FROM=64, TO=8),
        bind(I.SignedNarrow, FROM=64, TO=32), bind(I.PackBytes), bind(I.TableIndex)]
