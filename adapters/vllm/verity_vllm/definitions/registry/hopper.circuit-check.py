"""circuit-check's bindings of `verity_vllm.definitions.registry.hopper`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions in the tiny whole-model configuration (`verity.circuits.tiny`, the vLLM tests')."""
    from verity.circuits.tiny import TINY

    from verity_vllm.definitions.registry import hopper

    return [
        ("SERVE_HOPPER", lambda: hopper.SERVE_HOPPER(TINY, 3, 2)),
    ]
