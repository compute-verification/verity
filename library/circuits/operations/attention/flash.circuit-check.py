"""circuit-check's bindings of `operations.attention.flash`, at the smallest statics that run each arm: a first tile alone; one
head of 17 keys (a full tile, then a tile of one key) under each routine, its first tile unchecked; each routine's split end
and combine (fa3's with its lse); the merge of two heads; and the LUT attention over three keys with its pieces."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import flash as F

    row = dict(keys=17, heads=1, kv_heads=1, head_size=16, tile=16)
    return [
        bind(F.FlashAttentionTile, head_size=16, visible=1, first=True, tile=16, instruction="ampere_mma", routine="fa2",
             checked=True, softcap=False),
        bind(F.FlashAttention, **row, instruction="hopper_wgmma", routine="fa3", masked_from=1, softcap=False, split=None, lse=False),
        bind(F.FlashAttention, **row, instruction="ampere_mma", routine="fa2", masked_from=1, softcap=False, split=None, lse=False),
        bind(F.FlashAttention, **row, instruction="hopper_wgmma", routine="fa2", masked_from=1, softcap=True, split=None, lse=False),
        bind(F.FlashAttentionSplitEnd, head_size=16, routine="fa2"),
        bind(F.FlashAttentionSplitEnd, head_size=16, routine="fa3"),
        bind(F.FlashAttentionCombine, splits=2, head_size=16, routine="fa2", lse=False),
        bind(F.FlashAttentionCombine, splits=2, head_size=16, routine="fa3", lse=True),
        bind(F.MergeAttentionStates, heads=2, head_size=8),
        bind(F.LutAttentionSoftmax, keys=3),
        bind(F.LutAttentionOutput),
        bind(F.LutAttentionScale),
        bind(F.LutAttention, head_size=32, keys=3),
    ]
