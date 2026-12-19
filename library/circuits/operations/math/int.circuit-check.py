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
    return [bind(d, width=w) for d, ws in widths.items() for w in ws] + [
        bind(I.ZeroExtend, width=8, out_width=16), bind(I.ZeroExtend, width=8, out_width=64),
        bind(I.Truncate, width=64, out_width=8),
        bind(I.SignedNarrow, width=64, out_width=32), bind(I.PackBytes), bind(I.TableIndex)]
