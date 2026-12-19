"""circuit-check's bindings of `operations.reference`, at the smallest statics that run each branch."""
from __future__ import annotations

from typing import Any


def _reference_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import reference as R

    return [
        bind(R.ReferenceDot, width=4),
        bind(R.ReferenceLinear, width=4, outputs=2, format="bf16", bias=True),
        bind(R.ReferenceLinear, width=4, outputs=2, format="f32", bias=False),
        *[bind(R.ReferencePointwise, width=1 if op == "gelu_tanh" else 2, format=f, operation=op) for op in R.POINTWISE for f in R.FORMATS],
        bind(R.ReferenceRmsNorm, width=4, format="bf16"),
        bind(R.ReferenceLayerNorm, width=4, format="bf16"),
        bind(R.ReferenceSoftmax, width=4, format="f32"),
        bind(R.ReferenceRotaryEmbedding, heads=2, width=4, format="bf16"),
        bind(R.ReferenceAttention, keys=2, heads=2, kv_heads=1, width=4, format="bf16", scale="multiply"),
        bind(R.ReferenceAttention, keys=2, heads=2, kv_heads=1, width=4, format="f32", scale="divide"),
        bind(R.ReferenceEmbedding, vocabulary=8, width=4, format="bf16"),
        bind(R.ReferenceEmbedding, vocabulary=8, width=4, format="f32"),
        bind(R.ReferenceArgmax, vocabulary=8, format="bf16"),
        bind(R.ReferenceArgmax, vocabulary=8, format="f32"),
    ]
