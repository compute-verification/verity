"""circuit-check's bindings of `operations.attention.eager_backward`: the softmax backward at 6, a row at width 64, the head sum
of two and of three query heads, and the backward of 16 keys, four query heads on two KV heads of 16."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import eager_backward as E

    return [
        bind(E.SoftmaxWarpBackward, width=6),
        bind(E.EagerAttentionBackwardSoftmaxRow, keys=6, width=64),
        bind(E.EagerAttentionBackwardHeadSum, repeats=2, width=16),
        bind(E.EagerAttentionBackwardHeadSum, repeats=3, width=4),
        bind(E.EagerAttentionBackward, keys=16, heads=4, kv_heads=2, width=16),
    ]
