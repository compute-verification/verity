"""circuit-check's bindings of `operations.moe.experts`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations.moe import experts as X

    def triton(**s):
        return bind(X.ExpertMatmul, routine="triton", quantization=None, **s)

    bf16 = dict(format="bf16", step=BG.HopperBF16WgmmaDot16, group_size=None, depth_tile=None, scale_order=None)
    e4m3 = dict(experts=None, width=1, format="e4m3")
    trtllm = dict(experts=None, depth=128, format="e4m3", routine="trtllm", routed_weight=False, step=None, group_size=128, depth_tile=None, scale_order=None)
    chunk = dict(experts=3, depth=64, depth_tile=32, step=BG.HopperE4m3MmaV2Dot32, first=False)
    return [
        triton(experts=2, depth=16, width=2, routed_weight=False, **bf16),
        triton(experts=2, depth=16, width=2, routed_weight=True, **bf16),
        triton(depth=64, routed_weight=False, step=BG.BlackwellE4m3QmmaDot32, group_size=32, depth_tile=32, scale_order="activation_first", **e4m3),
        triton(depth=64, routed_weight=False, step=BG.HopperE4m3MmaV2Dot32, group_size=32, depth_tile=32, scale_order="activation_first", **e4m3),
        triton(depth=128, routed_weight=True, step=BG.HopperE4m3MmaV2Dot32, group_size=128, depth_tile=128, scale_order="weight_first", **e4m3),
        bind(X.ExpertMatmulTile, group_size=32, scale_order="activation_first", last=False, **chunk),
        bind(X.ExpertMatmulTile, group_size=64, scale_order="weight_first", last=True, **chunk),
        bind(X.ExpertMatmulElement, **trtllm),
        bind(X.ExpertMatmulGroupE4m3),
    ]
