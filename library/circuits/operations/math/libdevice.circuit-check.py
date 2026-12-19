"""circuit-check's bindings of `operations.math.libdevice`, each routine at every value of its statics."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.math import libdevice as D

    fixed = (D.ExpF32Reduction, D.ExpF32Scale, D.Exp2F32Reduction, D.Exp2F32Scale, D.SpecialFunctionLog2F32,
             D.SpecialFunctionLog2MantissaF32, D.SqrtF32ToBf16, D.Exp2Table)
    routines = {D.ExpF32: ("correctly_rounded", "cuda_expf"), D.Exp2F32: ("cuda_exp2f", "ex2_approx", "polynomial"),
                D.LogF32: tuple(D.LOG_ROUTINES), D.Log2F32: ("cuda_log2f", "special_function"),
                D.ReciprocalF32: ("cuda_fdividef",), D.TanhF32: ("correctly_rounded",), D.TanhBfloat16: ("correctly_rounded",),
                D.SigmoidF32: tuple(D.SIGMOID_ROUTINES), D.ExpDifferenceF32: ("triton",), D.PowHalfF64: ("glibc",)}
    return [bind(d) for d in fixed] + [bind(d, routine=r) for d, rs in routines.items() for r in rs]
