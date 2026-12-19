"""circuit-check's bindings of `operations.attention.indexer`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import indexer as I

    return [
        bind(I.IndexerKey, width=32, rotary_width=16, epsilon=1e-6),
        bind(I.IndexerQuery, heads=2, width=32, rotary_width=16, routine="triton"),
        bind(I.IndexerQuery, heads=2, width=32, rotary_width=16, routine="cute_dsl"),
        bind(I.IndexerLogits, key_count=2, heads=16, width=32, routine="deepgemm_wgmma"),
        bind(I.IndexerLogits, key_count=2, heads=8, width=32, routine="deepgemm_tcgen05"),
        bind(I.LatentCacheRow, latent_width=256, rotary_width=8, epsilon=1e-5, format="bf16", tile_size=None),
        bind(I.LatentCacheRow, latent_width=256, rotary_width=8, epsilon=1e-5, format="e4m3", tile_size=None),
        bind(I.LatentCacheRow, latent_width=256, rotary_width=8, epsilon=1e-5, format="e4m3_tiles", tile_size=64),
        bind(I.LatentAttentionQuery, heads=2, latent_width=64, rotary_width=8, query_scale=0.5),
    ]
