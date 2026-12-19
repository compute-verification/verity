"""circuit-check's bindings of `operations.position.rope`, at the smallest statics that run each routine and pairing."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.position import rope as R

    return [
        bind(R.RotaryEmbedding, heads=2, width=8, pairing="halves", routine="vllm", norm=None),
        bind(R.RotaryEmbedding, heads=2, width=8, pairing="interleaved", routine="vllm", norm=None),
        bind(R.RotaryEmbedding, heads=1, width=4, pairing="halves", routine="inductor", norm=None),
        bind(R.RotaryEmbedding, heads=2, width=8, pairing="halves", routine="aten", norm=None),
        bind(R.RotaryEmbeddingHeadBf16, width=16),
        bind(R.RotaryEmbedding, heads=1, width=64, pairing="halves", routine="inductor", norm=(1, 64, 1)),
    ]
