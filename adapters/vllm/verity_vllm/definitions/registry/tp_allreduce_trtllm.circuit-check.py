"""circuit-check's bindings of `verity_vllm.definitions.registry.tp_allreduce_trtllm`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """FlashInfer's trtllm all-reduce of 8 elements two-shot in bf16, and its fused norm at N = 512 over a 2-CTA cluster
    two-shot with the + EPS contracted."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import tp_allreduce_trtllm as TT

    return [
        ("AllReduceTrtllm_v1", lambda: bind(TT.AllReduceTrtllm, WORLD=8, N=8, SHOT=2, FP32ACC=False)),
        ("AllReduceRmsNormTrtllm_v1",
         lambda: bind(TT.AllReduceRmsNormTrtllm, WORLD=8, N=512, SHOT=2, CLUSTER=2, EPS=1e-5, FMA=True)),
    ]
