"""circuit-check's bindings of `operations.training.layers`, at the smallest statics that run each Definition and math."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.training import layers as T

    return [
        bind(T.LayerNorm, width=4),
        bind(T.RmsNormForward, width=128, lanes=32),
        bind(T.RmsNormBackward, width=128, lanes=32),
        bind(T.RmsNormWeightGradient, rows=64, blocks=1),
        bind(T.RotaryEmbeddingForward, width=8),
        bind(T.RotaryEmbeddingForward, width=16),
        bind(T.RotaryEmbeddingBackward, width=8),
        bind(T.RotaryEmbeddingBackward, width=16),
        bind(T.SiluBackward, width=2, math="fma"),
        bind(T.SiluBackward, width=2, math="mul_add"),
        bind(T.SiluBackwardReduction, width=8),
    ]
