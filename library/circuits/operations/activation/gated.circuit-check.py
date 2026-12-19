"""circuit-check's bindings of `operations.activation.gated`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.activation import gated as G

    return [
        bind(G.GatedAct, I=8, ACT="silu", MATH="expf", UP=True, QUANT=None),
        bind(G.GatedAct, I=8, ACT="silu", MATH="rn", UP=True, QUANT=None),
        bind(G.GatedAct, I=1, ACT="gelu_tanh", MATH="cuda", UP=True, QUANT=None),
        bind(G.GatedAct, I=8, ACT="gelu_erf", MATH="cuda", UP=False, QUANT=None),
        bind(G.GatedAct, I=8, ACT="silu", MATH="triton", UP=True, QUANT=("e4m3", 4, "triton")),
        bind(G.GatedAct, I=8, ACT="silu", MATH="trtllm", UP=True, QUANT=("e4m3", 4, "trtllm")),
    ]
