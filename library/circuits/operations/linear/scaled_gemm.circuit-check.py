"""circuit-check's bindings of `operations.linear.scaled_gemm`, at the smallest statics that run each layout and quantiser."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from operations.linear import scaled_gemm as S

    hopper, blackwell = BG.HopperE4m3QgmmaDot32, BG.BlackwellE4m3QmmaDot32
    none = dict(SWAP=None, BIAS=False)
    return [
        bind(S.ScaledGemm, K=32, N=2, FORMAT="e4m3", G=None, SCALES="tensor", SWAP=True, DOT=hopper, BIAS=False, H=None),
        bind(S.ScaledGemm, K=64, N=2, FORMAT="e4m3", G=None, SCALES="tensor", SWAP=False, DOT=blackwell, BIAS=True, H=None),
        bind(S.ScaledGemm, K=64, N=2, FORMAT="e4m3", G=32, SCALES="block", DOT=hopper, H=None, **none),
        bind(S.ScaledGemm, K=64, N=34, FORMAT="e4m3", G=32, SCALES="block", DOT=blackwell, H=None, **none),
        bind(S.ScaledGemm, K=64, N=2, FORMAT="e4m3", G=32, SCALES="block", DOT=hopper, H=2, **none),
        bind(S.ScaledGemm, K=128, N=2, FORMAT="mxf8", G=128, SCALES="block", DOT=BG.E4m3Mxf8Dot32, H=None, **none),
        bind(S.ScaledGemm, K=256, N=2, FORMAT="mxf8", G=128, SCALES="rows", DOT=BG.E4m3Mxf8Dot32, H=None, **none),
        bind(S.ScaledGemm, K=64, N=2, FORMAT="nvfp4", G=16, SCALES="rows", DOT=BG.BlackwellNvf4OmmaDot64, H=None, **none),
        bind(S.ScaledGemm, K=32, N=2, FORMAT="int8", G=None, SCALES="channel", DOT=BG.BlackwellS8ImmaDot32, H=None, **none),
        bind(S.ScaledLinear, K=128, N=2, FORMAT="e4m3", G=128, SCALES="block", DOT=hopper, QUANTIZATION="flashinfer", **none),
        bind(S.ScaledLinear, K=128, N=2, FORMAT="e4m3", G=128, SCALES="block", DOT=hopper, QUANTIZATION="ue8m0", **none),
    ]
