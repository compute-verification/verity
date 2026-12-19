"""circuit-check's bindings of `operations.attention.sparse_mla`, at the smallest statics that run each routine and unit."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG
    from verity.circuits.ops.boolean.versions import boolean_version
    from verity.circuits.ops.prims import BlackwellE4m3QmmaDot32

    from operations.attention import sparse_mla as M

    bf, e8 = BG.HopperBF16WgmmaDot16, boolean_version(BlackwellE4m3QmmaDot32)
    S = dict(rope_width=16, latent_width=16, scale=0.0625)
    fa3 = dict(routine="fa3", format="bf16")
    trt, trt8 = dict(routine="trtllm", format="bf16"), dict(routine="trtllm", format="e4m3")
    blk = dict(tile=16, step=bf, **S)
    return [
        bind(M.SparseMlaAttention, keys=5, heads=2, tile=16, step=bf, split=1, output_scale=None, **fa3, **S),
        bind(M.SparseMlaAttentionHead, keys=17, tile=16, step=bf, split=2, output_scale=None, **fa3, **S),
        bind(M.SparseMlaAttention, keys=5, heads=2, tile=32, step=bf, split=1, output_scale=None, **trt, **S),
        bind(M.SparseMlaAttentionHead, keys=70, tile=32, step=e8, split=2, output_scale=1.0, **trt8, **S),
        *(bind(M.SparseMlaAttentionBlock, visible=n, first=f, live=live, **blk) for n, f in ((5, True), (16, False)) for live in (False, True)),
        *(bind(M.SparseMlaAttentionBlockScores, visible=n, first=f, columns=16, **blk) for n, f in ((5, True), (16, False))),
        *(bind(M.SparseMlaAttentionKeyRows, visible=16, columns=16, column_block=0, live=live) for live in (False, True)),
        bind(M.SparseMlaAttentionValues, visible=5, first=True, tile=16, step=bf, columns=4, column_block=0, **fa3),
        bind(M.SparseMlaAttentionValues, visible=16, first=False, tile=16, step=bf, columns=8, column_block=1, **fa3),
        bind(M.SparseMlaAttentionValues, visible=5, first=True, tile=32, step=bf, columns=4, column_block=0, **trt),
        bind(M.SparseMlaAttentionValues, visible=5, first=True, tile=32, step=e8, columns=4, column_block=0, **trt8),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=4, output_scale=None, **fa3),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=8, output_scale=None, **trt),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=8, output_scale=1.0, **trt8),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=8, column_block=1, lanes=4, scale=0.0625, output_scale=None, **fa3),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=16, column_block=0, lanes=8, scale=None, output_scale=None, **trt),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=16, column_block=0, lanes=8, scale=None, output_scale=1.0, **trt8),
        *(bind(M.SparseMlaAttentionMerge, split=3, latent_width=16, scale=None, lse=lse, **fa3) for lse in (False, True)),
        bind(M.SparseMlaAttentionMerge, split=3, latent_width=16, scale=0.0625, lse=False, **trt),
        bind(M.SparseMlaAttentionMerge, split=3, latent_width=16, scale=0.0625, lse=False, **trt8),
        bind(M.SparseMlaAttentionTileScores, rope_width=16, latent_width=16, keys=5, step=bf, format="bf16"),
        bind(M.SparseMlaAttentionTileScores, rope_width=16, latent_width=16, keys=5, step=e8, format="e4m3"),
        *(bind(M.SparseMlaAttentionTileSoftmax, visible=n, first=f, tile=32, scale=0.0625, format=fmt)
          for n, f in ((20, True), (32, False)) for fmt in ("bf16", "e4m3")),
        bind(M.SparseMlaAttentionQuery, heads=2, latent_width=64, rope_width=8, query_scale=0.5),
    ]
