"""circuit-check's bindings of `operations.math.libdevice`, each routine at every value of its statics."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.math import libdevice as D

    fixed = (D.LibdeviceExpReduce, D.LibdeviceExpScale, D.LibdeviceExp, D.Exp2ApproximateReduce, D.Exp2ApproximateScale,
             D.Exp2Approximate, D.LibdeviceExp2, D.LibdeviceLog2, D.LibdeviceFastDivideReciprocal, D.Log2ApproximateFlushToZero,
             D.Log2ApproximateMantissa, D.Exp2Table, D.ExpOfDifferenceApproximate, D.F32SquareRootToBf16, D.F64PowerHalf,
             D.Exp2Polynomial)
    return [bind(d) for d in fixed] + [
        *(bind(D.LibdeviceLog, FTZ=f, NAN=n) for f, n in ((True, "gpu"), (False, "gpu"), (True, "quiet"))),
        *(bind(D.Sigmoid, ROUTINE=r) for r in D.ROUTINES),
    ]
