"""circuit-check's bindings of `operations.attention.flash`, at the smallest statics that run each arm: a first tile alone; one
head of 17 keys (a full tile, then a tile of one key) under each routine, its first tile unchecked, and under fa3 in two splits
with its lse; each routine's split end and combine (fa3's with its lse); the merge of two heads; and the LUT attention over
three keys with its pieces; and the causal head without flush at width 16 and tiles of 16: a diagonal tile of 5 keys, a full
tile after it, a row over those two, a split of 5 keys, the combine, a row over two of four splits, and heads of 16 keys and of
64 in four splits."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import flash as F

    row = dict(keys=17, heads=1, kv_heads=1, width=16, tile=16)
    return [
        bind(F.FlashAttentionTile, width=16, visible=1, first=True, tile=16, step="ampere_mma", routine="fa2",
             checked=True, softcap=False, scale=None),
        bind(F.FlashAttention, **row, step="hopper_wgmma", routine="fa3", masked_from=1, softcap=False, split=None, lse=False, scale=None),
        bind(F.FlashAttention, **row, step="ampere_mma", routine="fa2", masked_from=1, softcap=False, split=None, lse=False, scale=None),
        bind(F.FlashAttention, **row, step="hopper_wgmma", routine="fa2", masked_from=1, softcap=True, split=None, lse=False, scale=None),
        bind(F.FlashAttention, **row, step="hopper_wgmma", routine="fa3", masked_from=1, softcap=False, split=(2, 1), lse=True,
             scale=0.25),
        bind(F.FlashAttentionSplitEnd, width=16, routine="fa2", scale=0.25),
        bind(F.FlashAttentionSplitEnd, width=16, routine="fa3", scale=0.0625),
        bind(F.FlashAttentionCombine, splits=2, width=16, routine="fa2", lse=False),
        bind(F.FlashAttentionCombine, splits=2, width=16, routine="fa3", lse=True),
        bind(F.MergeAttentionStates, heads=2, width=8),
        bind(F.LutAttentionSoftmax, keys=3),
        bind(F.LutAttentionOutput),
        bind(F.LutAttentionScale, scale=32 ** -0.5),
        bind(F.LutAttention, width=32, keys=3, scale=32 ** -0.5),
        bind(F.FlashAttentionHeadTile, width=16, tile=16, visible=5, first=True),
        bind(F.FlashAttentionHeadTile, width=16, tile=16, visible=16, first=False),
        bind(F.FlashAttentionHeadRow, width=16, tile=16, tiles=2, visible=5, split=None),
        bind(F.FlashAttentionHeadSplit, width=16, tile=16, visible=5),
        bind(F.FlashAttentionHeadCombine, width=16),
        bind(F.FlashAttentionHeadRow, width=16, tile=16, tiles=2, visible=5, split=(4, 1)),
        bind(F.FlashAttentionHead, keys=16, width=16, tile=16, split=None),
        bind(F.FlashAttentionHead, keys=64, width=16, tile=16, split=(4, 1)),
    ]
