"""circuit-check's bindings of `verity_vllm.definitions.registry.tp_allreduce_ring`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """NCCL's ring all-reduce of 64 elements on 2 channels (8 runs, one per ring position)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import tp_allreduce_ring as TR

    return [
        ("AllReduceNcclRing_v1", lambda: bind(TR.AllReduceNcclRing, WORLD=8, SIZE=64, RING=tuple(range(8)), CHANNELS=2)),
    ]
