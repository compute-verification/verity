"""circuit-check's bindings of `operations.attention.flash_backward`, at width 32, query tiles of 16 and key tiles of 32: a row's
sums with four threads and with eight (width 64), a row against a tile of which it sees 5 keys and all, a key through its first
query tile and a later one, a key's end, a row's dQ from five parts in two buffers, and a head of 16 keys (one tile)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import flash_backward as F

    return [
        bind(F.FlashAttentionBackwardRowSum, width=32),
        bind(F.FlashAttentionBackwardRowSum, width=64),
        bind(F.FlashAttentionBackwardRow, width=32, tile=32, visible=5),
        bind(F.FlashAttentionBackwardRow, width=32, tile=32, visible=32),
        bind(F.FlashAttentionBackwardKey, width=32, query_tile=16, first=True),
        bind(F.FlashAttentionBackwardKey, width=32, query_tile=16, first=False),
        bind(F.FlashAttentionBackwardKeyEnd, width=32),
        bind(F.FlashAttentionBackwardQueryEnd, width=32, parts=5, buffers=2),
        bind(F.FlashAttentionBackward, keys=16, width=32, query_tile=16, tile=16, buffers=1),
    ]
