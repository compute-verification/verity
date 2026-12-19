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
    S = dict(DR=16, DV=16, SCALE=0.0625)
    fa3 = dict(ROUTINE="fa3", FORMAT="bf16")
    trt, trt8 = dict(ROUTINE="trtllm", FORMAT="bf16"), dict(ROUTINE="trtllm", FORMAT="e4m3")
    blk = dict(BN=16, DOT=bf, **S)
    return [
        bind(M.SparseMlaAttention, T=5, NH=2, BN=16, DOT=bf, SPLIT=1, OUTPUT_SCALE=None, **fa3, **S),
        bind(M.SparseMlaAttentionHead, T=17, BN=16, DOT=bf, SPLIT=2, OUTPUT_SCALE=None, **fa3, **S),
        bind(M.SparseMlaAttention, T=5, NH=2, BN=32, DOT=bf, SPLIT=1, OUTPUT_SCALE=None, **trt, **S),
        bind(M.SparseMlaAttentionHead, T=70, BN=32, DOT=e8, SPLIT=2, OUTPUT_SCALE=1.0, **trt8, **S),
        *(bind(M.SparseMlaKeyBlock, NVIS=n, FIRST=f, LIVE=live, **blk) for n, f in ((5, True), (16, False)) for live in (False, True)),
        *(bind(M.SparseMlaScoresSoftmax, NVIS=n, FIRST=f, G=16, **blk) for n, f in ((5, True), (16, False))),
        *(bind(M.SparseMlaKeyRows, NVIS=16, W=16, C=0, LIVE=live) for live in (False, True)),
        bind(M.SparseMlaValues, NVIS=5, FIRST=True, BN=16, DOT=bf, G=4, C=0, **fa3),
        bind(M.SparseMlaValues, NVIS=16, FIRST=False, BN=16, DOT=bf, G=8, C=1, **fa3),
        bind(M.SparseMlaValues, NVIS=5, FIRST=True, BN=32, DOT=bf, G=4, C=0, **trt),
        bind(M.SparseMlaValues, NVIS=5, FIRST=True, BN=32, DOT=e8, G=4, C=0, **trt8),
        bind(M.SparseMlaEnd, DV=16, LANES=4, OUTPUT_SCALE=None, **fa3),
        bind(M.SparseMlaEnd, DV=16, LANES=8, OUTPUT_SCALE=None, **trt),
        bind(M.SparseMlaEnd, DV=16, LANES=8, OUTPUT_SCALE=1.0, **trt8),
        bind(M.SparseMlaPartialEnd, DV=16, G=8, C=1, LANES=4, SCALE=0.0625, OUTPUT_SCALE=None, **fa3),
        bind(M.SparseMlaPartialEnd, DV=16, G=16, C=0, LANES=8, SCALE=None, OUTPUT_SCALE=None, **trt),
        bind(M.SparseMlaPartialEnd, DV=16, G=16, C=0, LANES=8, SCALE=None, OUTPUT_SCALE=1.0, **trt8),
        *(bind(M.SparseMlaMerge, SPLIT=3, DV=16, SCALE=None, LSE=lse, **fa3) for lse in (False, True)),
        bind(M.SparseMlaMerge, SPLIT=3, DV=16, SCALE=0.0625, LSE=False, **trt),
        bind(M.SparseMlaMerge, SPLIT=3, DV=16, SCALE=0.0625, LSE=False, **trt8),
        bind(M.SparseMlaScores, DR=16, DV=16, NK=5, DOT=bf, FORMAT="bf16"),
        bind(M.SparseMlaScores, DR=16, DV=16, NK=5, DOT=e8, FORMAT="e4m3"),
        *(bind(M.SparseMlaSoftmax, NVIS=n, FIRST=f, BN=32, SCALE=0.0625, FORMAT=fmt)
          for n, f in ((20, True), (32, False)) for fmt in ("bf16", "e4m3")),
    ]
