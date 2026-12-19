"""circuit-check's bindings of `operations.quant.quantize`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.quant import quantize as Q

    def q(width, group_size, fmt, scaling, routine, scale_format="f32"):
        return bind(Q.Quantize, width=width, group_size=group_size, format=fmt, scaling=scaling, routine=routine,
                    scale_format=scale_format)

    return [
        q(32, 32, "e4m3", "power_of_two", "per_group"),
        q(32, 32, "e4m3", "power_of_two", "per_group", "ue8m0"),
        q(32, 32, "e4m3", "absmax", "per_group"),
        q(128, 128, "e4m3", "absmax", "flashinfer"),
        q(4, 4, "e4m3", "power_of_two", "triton"),
        q(32, 32, "e4m3", "absmax", "ds_mla"),
        q(256, 256, "e4m3", "absmax", "per_token"),
        q(4, 4, "e4m3", "given", "static_div_full"),
        q(4, 4, "e4m3", "given", "static_cuda"),
        q(4, 4, "int8", "absmax", "int8_exact"),
        q(4, 4, "int8", "given", "int8_exact"),
        q(16, 16, "e2m1", "absmax", "nvfp4"),
        bind(Q.Dequantize, width=4, group_size=4, format="e4m3"),
    ]
