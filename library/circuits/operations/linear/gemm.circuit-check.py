"""circuit-check's bindings of `operations.linear.gemm`, at the smallest statics that run each routine."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean import gemm as BG

    from op_circuits.registry.boolean_tf32_wgmma import HopperTf32WgmmaDot8V2 as TF32

    from operations.linear import gemm as G

    H2, H3, A = BG.HopperBF16WgmmaDot16, BG.HopperBF16WgmmaDot16V3, BG.AmpereBF16TcDot16

    def mm(k, n, step, routine, output, batch=None, biased=False):
        return bind(G.Matmul, k=k, n=n, batch=batch, step=step, routine=routine, output=output, biased=biased)

    return [
        mm(32, 3, H2, "tiled", "f32"),
        mm(32, 3, H3, "tiled", "bf16", batch=2),
        mm(40, 3, H3, "tiled", "bf16"),
        mm(32, 4, A, "tiled", "bf16", biased=True),
        mm(16, 2, TF32, "tiled", "f32"),
        mm(64, 3, H2, ("split_k", 4, "f32"), "bf16"),
        mm(64, 3, H3, ("split_k", 4, "bf16"), "bf16"),
        mm(64, 3, H3, ("split_k", 4, None), "bf16"),
        mm(64, 3, H3, ("split_k", 3, "bf16", 8, 16), "bf16"),
        mm(64, 2, None, ("lanes", 16, 1, "fma"), "bf16"),
        mm(101, 1, None, ("lanes", 32, 2, "fma"), "f32"),
        mm(128, 2, None, ("lanes", 64, 2, "mul_add"), "f32"),
        mm(128, 2, H2, ("cluster_split_k", 2, 32, 2), "f32"),
        bind(G.CreditedLinearInput, width=64, rows=1),
        bind(G.CreditedLinearOutput, width=2048, row_width=64),
    ]
