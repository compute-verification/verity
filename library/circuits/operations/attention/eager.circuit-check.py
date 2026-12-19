"""circuit-check's bindings of `operations.attention.eager`: the softmax at 6 (one element a lane), a row at width 64, and the
attention of 16 keys, four query heads on two KV heads of 16."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import eager as E

    return [
        bind(E.SoftmaxWarp, width=6),
        bind(E.EagerAttentionSoftmaxRow, keys=6, width=64),
        bind(E.EagerAttention, keys=16, heads=4, kv_heads=2, width=16),
    ]
