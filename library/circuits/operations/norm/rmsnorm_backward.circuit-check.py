"""circuit-check's bindings of `operations.norm.rmsnorm_backward`, at the smallest vectorized row and the fewest rows."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.norm import rmsnorm_backward as R

    return [bind(R.RmsNormBackward, width=128, block=32), bind(R.RmsNormBackwardWeight, rows=64, splits=1)]
