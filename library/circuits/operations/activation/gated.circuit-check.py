"""circuit-check's bindings of `operations.activation.gated`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.activation import gated as G

    return [
        bind(G.GatedActivation, width=8, activation="silu", routine="cuda_expf", gated=True, quantization=None),
        bind(G.GatedActivation, width=8, activation="silu", routine="correctly_rounded", gated=True, quantization=None),
        bind(G.GatedActivation, width=1, activation="gelu_tanh", routine="cuda", gated=True, quantization=None),
        bind(G.GatedActivation, width=8, activation="gelu_erf", routine="cuda", gated=False, quantization=None),
        bind(G.GatedActivation, width=8, activation="silu", routine="triton", gated=True, quantization=("e4m3", 4, "triton")),
        bind(G.GatedActivation, width=8, activation="silu", routine="trtllm", gated=True, quantization=("e4m3", 4, "trtllm")),
    ]
