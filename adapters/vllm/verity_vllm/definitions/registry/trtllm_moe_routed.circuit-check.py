"""circuit-check's bindings of `verity_vllm.definitions.registry.trtllm_moe_routed`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """The routed experts at a small stack (2 experts, top-1, H = I = 128: a larger stack is past Flock's proved range)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import trtllm_moe_routed as X

    return [
        ("MoeFfnTrtllm_v1/small", lambda: bind(X.MoeFfnTrtllm, E=2, TOPK=1, SCALE=2.5, H=128, I=128)),
    ]
