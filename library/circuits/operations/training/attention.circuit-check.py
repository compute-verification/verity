"""circuit-check's bindings of `operations.training.attention`, at the smallest statics that run each part."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """The flash forward at width 16 and tiles of 16: a diagonal tile of 5 keys (its fourth lane empty), a full tile after it, a
    row over those two, a split of 5 keys, the combine and a row over two of four splits. The flash backward at width 32,
    query tiles of 16 and key tiles of 32: a row's sums with four threads and with eight (width 64), a row against a tile of which
    it sees 5 keys and all, a key through its first query tile and a later one, a key's end and a row's dQ from five parts in
    two buffers. The eager rows: the softmax and its backward at 6 (one element a lane), the attention row and its backward at
    width 64, and the head sum of two and three query heads."""
    from verity.circuits.defs import bind

    from operations.training import attention as A

    return [
        bind(A.CausalAttentionTile, width=16, tile=16, visible=5, first=True),
        bind(A.CausalAttentionTile, width=16, tile=16, visible=16, first=False),
        bind(A.CausalAttentionRow, width=16, tile=16, tiles=2, visible=5, split=None),
        bind(A.CausalAttentionSplit, width=16, tile=16, visible=5),
        bind(A.CausalAttentionCombine, width=16),
        bind(A.CausalAttentionRow, width=16, tile=16, tiles=2, visible=5, split=(4, 1)),
        bind(A.CausalAttentionBackwardRowSum, width=32),
        bind(A.CausalAttentionBackwardRowSum, width=64),
        bind(A.CausalAttentionBackwardRow, width=32, tile=32, visible=5),
        bind(A.CausalAttentionBackwardRow, width=32, tile=32, visible=32),
        bind(A.CausalAttentionBackwardKey, width=32, query_tile=16, first=True),
        bind(A.CausalAttentionBackwardKey, width=32, query_tile=16, first=False),
        bind(A.CausalAttentionBackwardKeyEnd, width=32),
        bind(A.CausalAttentionBackwardQueryEnd, width=32, parts=5, buffers=2),
        bind(A.SoftmaxWarp, width=6),
        bind(A.SoftmaxWarpBackward, width=6),
        bind(A.CausalAttentionSoftmaxRow, keys=6, width=64),
        bind(A.CausalAttentionBackwardSoftmaxRow, keys=6, width=64),
        bind(A.CausalAttentionBackwardHeadSum, repeats=2, width=16),
        bind(A.CausalAttentionBackwardHeadSum, repeats=3, width=4),
    ]


def _by_calls_roots() -> list[Any]:
    """The operations, checked by their calls: flash forward heads of 16 keys (one tile) and of 64 (four splits) at width 16,
    the flash backward of 64 keys at width 32 in two buffers, and the eager forward and backward of 16 keys, four query heads on
    two KV heads of 16."""
    from verity.circuits.defs import bind

    from operations.training import attention as A

    flash = dict(routine="flash_attention_2", heads=1, kv_heads=1)
    eager = dict(routine="eager", keys=16, heads=4, kv_heads=2, width=16)
    return [
        bind(A.CausalAttention, **flash, keys=16, width=16, tile=16, split=None),
        bind(A.CausalAttention, **flash, keys=64, width=16, tile=16, split=(4, 1)),
        bind(A.CausalAttentionBackward, **flash, keys=64, width=32, query_tile=16, tile=32, buffers=2),
        bind(A.CausalAttention, **eager, tile=None, split=None),
        bind(A.CausalAttentionBackward, **eager, query_tile=None, tile=None, buffers=None),
    ]
