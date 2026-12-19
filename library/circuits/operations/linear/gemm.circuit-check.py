"""circuit-check's bindings of `operations.linear.gemm`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from op_circuits.registry.boolean_tf32_wgmma import HopperTf32WgmmaDot8V2 as TF32

    from operations.linear import gemm as G

    H2, H3, A = BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3, BG.AmpereBF16TcDot16

    def mm(K, N, DOT, SCHEDULE, OUT, B=None, BIAS=False):
        return bind(G.MatrixMultiply, K=K, N=N, B=B, DOT=DOT, SCHEDULE=SCHEDULE, OUT=OUT, BIAS=BIAS)

    return [
        mm(32, 3, H2, "tile", "f32"),
        mm(32, 3, H3, "tile", "bf16", B=2),
        mm(40, 3, H3, "tile", "bf16"),
        mm(32, 4, A, "tile", "bf16", BIAS=True),
        mm(16, 2, TF32, "tile", "f32"),
        mm(64, 3, H2, ("splitk", 4, "f32"), "bf16"),
        mm(64, 3, H3, ("splitk", 4, "bf16"), "bf16"),
        mm(64, 3, H3, ("splitk", 4, "none"), "bf16"),
        mm(64, 3, H3, ("splitk", 3, "bf16", 8, 16), "bf16"),
        mm(64, 2, None, ("lanes", 16, 1, "fma"), "bf16"),
        mm(101, 1, None, ("lanes", 32, 2, "fma"), "f32"),
        mm(128, 2, None, ("lanes", 64, 2, "mul_add"), "f32"),
        mm(128, 2, H2, ("cluster", 2, 32, 2), "f32"),
        bind(G.CreditedLinearInput, K=64, R=1),
        bind(G.CreditedLinearOutput, N=2048, W=64),
    ]
