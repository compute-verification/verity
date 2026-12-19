"""circuit-check's bindings of `operations.moe.experts`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations.moe import experts as X

    def triton(**s):
        return bind(X.Experts, ROUTINE="triton", QUANTIZATION=None, **s)

    bf16 = dict(FORMAT="bf16", DOT=BG.HopperBF16WgmmaDot16, G=None, KB=None, SWAP=None)
    e4m3 = dict(E=None, N=1, FORMAT="e4m3")
    trtllm = dict(E=None, K=128, FORMAT="e4m3", ROUTINE="trtllm", ROUTED_WEIGHT=False, DOT=None, G=128, KB=None, SWAP=None)
    chunk = dict(E=3, K=64, KB=32, DOT=BG.HopperE4m3MmaV2Dot32, FIRST=False)
    return [
        triton(E=2, K=16, N=2, ROUTED_WEIGHT=False, **bf16),
        triton(E=2, K=16, N=2, ROUTED_WEIGHT=True, **bf16),
        triton(K=64, ROUTED_WEIGHT=False, DOT=BG.BlackwellE4m3QmmaDot32, G=32, KB=32, SWAP=False, **e4m3),
        triton(K=64, ROUTED_WEIGHT=False, DOT=BG.HopperE4m3MmaV2Dot32, G=32, KB=32, SWAP=False, **e4m3),
        triton(K=128, ROUTED_WEIGHT=True, DOT=BG.HopperE4m3MmaV2Dot32, G=128, KB=128, SWAP=True, **e4m3),
        bind(X.ExpertsCoordinateChunk, G=32, SWAP=False, LAST=False, **chunk),
        bind(X.ExpertsCoordinateChunk, G=64, SWAP=True, LAST=True, **chunk),
        bind(X.ExpertsCoordinate, **trtllm),
        bind(X.ExpertsQuantizeGroup),
    ]
