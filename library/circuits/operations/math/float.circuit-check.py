"""circuit-check's bindings of `operations.math.float`, each routine at every value of its statics."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.math import float as F

    fixed = (F.AddZeroF32, F.MulWideF32, F.MulF64, F.DivisionScaleF32, F.GreaterThanF32, F.GreaterOrEqualUnorderedF32,
             F.MaxF32, F.SqrtF32, F.RintF32, F.ConvertF16ToF32, F.ConvertF32ToOrderKey, F.ConvertOrderKeyToF32,
             F.PowerOfTwoCeilF32, F.PowerOfTwoCeilExponentF32, F.IsNanBf16)
    return [bind(d) for d in fixed] + [
        *(bind(F.SubtractF32, nan=n) for n in F.NANS),
        *(bind(F.FmaF32, routine="round_down", nan=n) for n in F.NANS),
        *(bind(F.MulConstantF32, constant=0x3FB8AA3B, flush_to_zero=f) for f in (False, True)),
        bind(F.LessThanF32, flush_to_zero=True), bind(F.CeilF32, flush_to_zero=True),
        *(bind(F.CompareZeroF32, comparison=c, flush_to_zero=True) for c in F.COMPARISONS),
        bind(F.ConvertF32ToS8, routine="toward_zero"), bind(F.ConvertF32ToI64, routine="toward_zero"),
        bind(F.ConvertF32ToU32LowByte, routine="toward_zero"), bind(F.ConvertF64ToU32, routine="nearest_even_saturate"),
        bind(F.ConvertF32ToF16, routine="nearest_even"),
        *(bind(F.ConvertF32ToBf16, routine=r) for r in F.BF16_ROUTINES),
        *(bind(F.ConvertE8m0ToBf16, routine=r) for r in F.E8M0_ROUTINES),
        *(bind(F.WarpReduceF32, operation=o) for o in F.WARP_OPERATIONS),
    ]
