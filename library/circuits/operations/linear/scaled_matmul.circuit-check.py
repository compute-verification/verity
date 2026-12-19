"""circuit-check's bindings of `operations.linear.scaled_matmul`, at the smallest statics that run each layout and quantiser."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations.linear import scaled_matmul as S

    hopper, blackwell = BG.HopperE4m3QgmmaDot32, BG.BlackwellE4m3QmmaDot32
    none = dict(scale_order=None, bias=False)
    return [
        bind(S.ScaledMatmul, depth=32, width=2, format="e4m3", group_size=None, scales="tensor", scale_order="activation_first", step=hopper, bias=False, groups=None),
        bind(S.ScaledMatmul, depth=64, width=2, format="e4m3", group_size=None, scales="tensor", scale_order="weight_first", step=blackwell, bias=True, groups=None),
        bind(S.ScaledMatmul, depth=64, width=2, format="e4m3", group_size=32, scales="block", step=hopper, groups=None, **none),
        bind(S.ScaledMatmul, depth=64, width=34, format="e4m3", group_size=32, scales="block", step=blackwell, groups=None, **none),
        bind(S.ScaledMatmul, depth=64, width=2, format="e4m3", group_size=32, scales="block", step=hopper, groups=2, **none),
        bind(S.ScaledMatmul, depth=128, width=2, format="mxf8", group_size=128, scales="block", step=BG.E4m3Mxf8Dot32, groups=None, **none),
        bind(S.ScaledMatmul, depth=256, width=2, format="mxf8", group_size=128, scales="rows", step=BG.E4m3Mxf8Dot32, groups=None, **none),
        bind(S.ScaledMatmul, depth=64, width=2, format="nvfp4", group_size=16, scales="rows", step=BG.BlackwellNvf4OmmaDot64, groups=None, **none),
        bind(S.ScaledMatmul, depth=32, width=2, format="int8", group_size=None, scales="channel", step=BG.BlackwellS8ImmaDot32, groups=None, **none),
        bind(S.ScaledLinear, depth=128, width=2, format="e4m3", group_size=128, scales="block", step=hopper, quantization="flashinfer", **none),
        bind(S.ScaledLinear, depth=128, width=2, format="e4m3", group_size=128, scales="block", step=hopper, quantization="ue8m0", **none),
    ]
