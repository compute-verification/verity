"""`softmax_backward`'s reference on f32 words: torch's softmax_warp_backward word by word."""
from __future__ import annotations

from verity.circuits.ops import fp32 as W
from verity.circuits.ops import scalar as SC

from operations.softmax_reference import lane_sums, warp_lanes

mul, fma = W.F32MulV2.evaluate, W.F32FmaV2.evaluate
neg = SC.F32Neg.evaluate


def softmax_backward(g, y):
    """torch's softmax_warp_backward on an f32 row: fma(-y, sum(g y), g y)."""
    tmp = [mul(a, b) for a, b in zip(g, y)]
    total = lane_sums(warp_lanes(tmp, 0))
    return [fma(neg(b), total, t) for b, t in zip(y, tmp)]


