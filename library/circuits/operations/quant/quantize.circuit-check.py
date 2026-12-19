"""circuit-check's bindings of `operations.quant.quantize`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.quant import quantize as Q

    def q(K, G, fmt, scale, routine, out="f32"):
        return bind(Q.Quantize, K=K, G=G, FORMAT=fmt, SCALE=scale, ROUTINE=routine, SCALE_OUT=out)

    return [
        q(32, 32, "e4m3", "ue8m0", "group"),
        q(32, 32, "e4m3", "ue8m0", "group", "byte"),
        q(32, 32, "e4m3", "absmax", "group"),
        q(128, 128, "e4m3", "absmax", "flashinfer"),
        q(4, 4, "e4m3", "ue8m0", "triton"),
        q(256, 256, "e4m3", "absmax", "token"),
        q(4, 4, "e4m3", "static", "rcp"),
        q(4, 4, "e4m3", "static", "cuda"),
        q(4, 4, "int8", "absmax", "token"),
        q(4, 4, "int8", "static", "token"),
        q(16, 16, "e2m1", "absmax", "nvfp4"),
        bind(Q.Dequantize, K=4, G=4, FORMAT="e4m3"),
    ]
