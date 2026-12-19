"""circuit-check's bindings of `operations.moe.experts`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations.moe import experts as X

    def triton(**s):
        return bind(X.ExpertMatmul, routine="triton", quantization=None, **s)

    bf16 = dict(format="bf16", dot=BG.HopperBF16WgmmaDot16, group_size=None, k_tile=None, swap_operands=None)
    e4m3 = dict(experts=None, n=1, format="e4m3")
    trtllm = dict(experts=None, k=128, format="e4m3", routine="trtllm", routed_weight=False, dot=None, group_size=128, k_tile=None, swap_operands=None)
    chunk = dict(experts=3, k=64, k_tile=32, dot=BG.HopperE4m3MmaV2Dot32, first=False)
    return [
        triton(experts=2, k=16, n=2, routed_weight=False, **bf16),
        triton(experts=2, k=16, n=2, routed_weight=True, **bf16),
        triton(k=64, routed_weight=False, dot=BG.BlackwellE4m3QmmaDot32, group_size=32, k_tile=32, swap_operands=False, **e4m3),
        triton(k=64, routed_weight=False, dot=BG.HopperE4m3MmaV2Dot32, group_size=32, k_tile=32, swap_operands=False, **e4m3),
        triton(k=128, routed_weight=True, dot=BG.HopperE4m3MmaV2Dot32, group_size=128, k_tile=128, swap_operands=True, **e4m3),
        bind(X.ExpertMatmulTile, group_size=32, swap_operands=False, last=False, **chunk),
        bind(X.ExpertMatmulTile, group_size=64, swap_operands=True, last=True, **chunk),
        bind(X.ExpertMatmulElement, **trtllm),
        bind(X.ExpertMatmulGroupE4m3),
    ]
