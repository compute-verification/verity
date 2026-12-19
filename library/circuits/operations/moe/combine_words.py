"""vLLM's `moe_sum` on words: a token's TOPK expert rows added in slot order.

    MoeSumCoordinate_v1{TOPK}   (col: TOPK bf16) -> bf16     the f32 sum from +0 in slot order, converted once
    MoeSum_v1{TOPK, H}          (y: TOPK x H bf16) -> H bf16
"""
from __future__ import annotations

from verity.circuits.defs import bind
from verity.circuits.ops.fp32 import F32Add
from verity.circuits.ops.prims import ZERO32, Bf16ToF32, F2fpBf16
from verity.circuits.refs import Coll, strided_view
from verity.circuits.types import Array

from operations.math.words import BF16
from operations.unregistered import composite

__all__ = ["MoeSum", "MoeSumCoordinate"]


@composite("MoeSumCoordinate", 1, ["TOPK"], lambda S: ((("col", Array(S.TOPK, BF16)),), BF16), conformance="exact-model-tested")
def MoeSumCoordinate(B, S, col):
    acc = B.call(ZERO32)
    for k in range(S.TOPK):
        acc = B.call(F32Add, acc, B.call(Bf16ToF32, col[k]))
    return B.call(F2fpBf16, acc)


@composite("MoeSum", 1, ["TOPK", "H"], lambda S: ((("y", Array(S.TOPK, Array(S.H, BF16))),), Array(S.H, BF16)),
           conformance="exact-model-tested")
def MoeSum(B, S, y):
    columns = Coll(Array(S.H, Array(S.TOPK, BF16)), strided_view(y, 0, S.TOPK, 1, S.H, S.H * S.TOPK))
    return B.batch(bind(MoeSumCoordinate, TOPK=S.TOPK), columns, axes=(0,))
