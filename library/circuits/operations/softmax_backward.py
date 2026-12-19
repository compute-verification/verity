"""The gradient of torch's softmax of an f32 row, as ``softmax_warp_backward`` computes it.

    SoftmaxBackward_v1{width}  (gradient, y: width f32) -> width f32

``_softmax_backward_data``: tmp = gradient y, the sums from +0 per lane (padded with +0), the warp's butterfly, then fma(-y,
sum, tmp). y is the forward's output. The reference is `softmax_backward_reference`.
"""
from __future__ import annotations

from verity.circuits.ops.boolean import elementwise as EW
from verity.circuits.silicon import fp
from verity.circuits.types import Array

from operations.softmax import F32, lane_sums, warp_lanes

__all__ = ["WIDTH_MAX", "SoftmaxBackward", "softmax_backward_gates"]

#: the warp kernel's widest row
WIDTH_MAX = 1024


def multiply_f32(C, a, b):
    return fp.f32_mul(C, a, b, nan_word=fp.F32_NAN_PTX)


def softmax_backward_gates(C, gs, ys):
    """`_softmax_backward_data`: tmp = g y, the sums from +0 per lane (padded with +0), the butterfly, then fma(-y, sum, tmp)."""
    tmp = [multiply_f32(C, g, y) for g, y in zip(gs, ys, strict=True)]
    total = lane_sums(C, warp_lanes(tmp, 0))
    return [fp.f32_fma(C, fp.f32_neg(y), total, t, nan_word=fp.F32_NAN_PTX) for y, t in zip(ys, tmp)]



def _signature(S):
    if isinstance(S.width, bool) or not isinstance(S.width, int) or not 1 <= S.width <= WIDTH_MAX:
        raise ValueError(f"SoftmaxBackward: width in [1, {WIDTH_MAX}], not {S.width!r}")
    return (("gradient", Array(S.width, F32)), ("y", Array(S.width, F32))), Array(S.width, F32)


SoftmaxBackward = EW.specialized(
    "SoftmaxBackward", 1, ("width",), lambda S: lambda C, *w: softmax_backward_gates(C, w[:S.width], w[S.width:]), _signature,
    doc="torch's softmax_warp_backward on an f32 row: " + softmax_backward_gates.__doc__)
