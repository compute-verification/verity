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
    S = dict(rope_width=16, latent_width=16, softmax_scale=0.0625)
    fa3 = dict(routine="fa3", format="bf16")
    trt, trt8 = dict(routine="trtllm", format="bf16"), dict(routine="trtllm", format="e4m3")
    blk = dict(block_size=16, dot=bf, **S)
    return [
        bind(M.SparseMlaAttention, keys=5, heads=2, block_size=16, dot=bf, splits=1, output_scale=None, **fa3, **S),
        bind(M.SparseMlaAttentionHead, keys=17, block_size=16, dot=bf, splits=2, output_scale=None, **fa3, **S),
        bind(M.SparseMlaAttention, keys=5, heads=2, block_size=32, dot=bf, splits=1, output_scale=None, **trt, **S),
        bind(M.SparseMlaAttentionHead, keys=70, block_size=32, dot=e8, splits=2, output_scale=1.0, **trt8, **S),
        *(bind(M.SparseMlaAttentionBlock, visible_keys=n, first=f, live=live, **blk) for n, f in ((5, True), (16, False)) for live in (False, True)),
        *(bind(M.SparseMlaAttentionBlockScores, visible_keys=n, first=f, columns=16, **blk) for n, f in ((5, True), (16, False))),
        *(bind(M.SparseMlaAttentionKeyRows, visible_keys=16, columns=16, column_block=0, live=live) for live in (False, True)),
        bind(M.SparseMlaAttentionValues, visible_keys=5, first=True, block_size=16, dot=bf, columns=4, column_block=0, **fa3),
        bind(M.SparseMlaAttentionValues, visible_keys=16, first=False, block_size=16, dot=bf, columns=8, column_block=1, **fa3),
        bind(M.SparseMlaAttentionValues, visible_keys=5, first=True, block_size=32, dot=bf, columns=4, column_block=0, **trt),
        bind(M.SparseMlaAttentionValues, visible_keys=5, first=True, block_size=32, dot=e8, columns=4, column_block=0, **trt8),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=4, output_scale=None, **fa3),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=8, output_scale=None, **trt),
        bind(M.SparseMlaAttentionEnd, latent_width=16, lanes=8, output_scale=1.0, **trt8),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=8, column_block=1, lanes=4, softmax_scale=0.0625, output_scale=None, **fa3),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=16, column_block=0, lanes=8, softmax_scale=None, output_scale=None, **trt),
        bind(M.SparseMlaAttentionSplitEnd, latent_width=16, columns=16, column_block=0, lanes=8, softmax_scale=None, output_scale=1.0, **trt8),
        *(bind(M.SparseMlaAttentionMerge, splits=3, latent_width=16, softmax_scale=None, lse=lse, **fa3) for lse in (False, True)),
        bind(M.SparseMlaAttentionMerge, splits=3, latent_width=16, softmax_scale=0.0625, lse=False, **trt),
        bind(M.SparseMlaAttentionMerge, splits=3, latent_width=16, softmax_scale=0.0625, lse=False, **trt8),
        bind(M.SparseMlaAttentionTileScores, rope_width=16, latent_width=16, keys=5, dot=bf, format="bf16"),
        bind(M.SparseMlaAttentionTileScores, rope_width=16, latent_width=16, keys=5, dot=e8, format="e4m3"),
        *(bind(M.SparseMlaAttentionTileSoftmax, visible_keys=n, first=f, block_size=32, softmax_scale=0.0625, format=fmt)
          for n, f in ((20, True), (32, False)) for fmt in ("bf16", "e4m3")),
    ]
