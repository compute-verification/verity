"""circuit-check's bindings of `operations.math.float`, each routine at every value of its statics."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.math import float as F

    fixed = (F.F32AddPositiveZero, F.F32MultiplyToF64, F.F64Multiply, F.DivisionNumeratorScale, F.F32GreaterThan,
             F.F32GreaterOrEqualUnordered, F.F32LessThanFlushToZero, F.F32Maximum, F.F32SquareRoot, F.F32CeilingFlushToZero,
             F.F32RoundToInteger, F.F32Exponential, F.F32Logarithm, F.F32HyperbolicTangent, F.Bf16HyperbolicTangent,
             F.F32ToS8Truncate, F.F32ToI64Truncate, F.F32ToU32TruncateLowByte, F.F64ToU32RoundSaturate, F.F16WidenToF32,
             F.F32NarrowToF16, F.F32ToOrderKey, F.F32FromOrderKey, F.PowerOfTwoCeiling, F.PowerOfTwoCeilingExponent,
             F.Bf16IsNotANumber)
    return [bind(d) for d in fixed] + [
        *(bind(F.F32Subtract, NAN=n) for n in F.NANS),
        *(bind(F.F32MultiplyAddRoundDown, NAN=n) for n in F.NANS),
        *(bind(F.F32MultiplyConstant, K=0x3FB8AA3B, FTZ=f) for f in (False, True)),
        *(bind(F.F32CompareZeroFlushToZero, COMPARISON=c) for c in F.COMPARISONS),
        *(bind(F.F32NarrowToBf16, SATURATE=s) for s in (False, True)),
        *(bind(F.E8m0WidenToBf16, ROUTINE=r) for r in F.E8M0_ROUTINES),
    ]
