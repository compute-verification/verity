"""circuit-check's bindings of `operations.position.rope`, at the smallest statics that run each kernel and style."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.position import rope as R

    return [
        bind(R.RotaryEmbedding, NH=2, D=8, STYLE="neox", IMPL="vllm", QK_NORM=None),
        bind(R.RotaryEmbedding, NH=2, D=8, STYLE="gptj", IMPL="vllm", QK_NORM=None),
        bind(R.RotaryEmbedding, NH=1, D=4, STYLE="neox", IMPL="inductor", QK_NORM=None),
        bind(R.RotaryEmbedding, NH=1, D=64, STYLE="neox", IMPL="inductor", QK_NORM=(1, 64, 1)),
    ]
