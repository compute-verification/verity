"""circuit-check's bindings of `operations.activation.gated_backward`, at the smallest widths under each contraction."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.activation import gated_backward as G

    return [
        bind(G.GatedActivationBackward, width=2, activation="silu", routine="cuda_expf", contraction="fma"),
        bind(G.GatedActivationBackward, width=2, activation="silu", routine="cuda_expf", contraction="mul_add"),
        bind(G.GatedActivationBackwardReduction, width=8),
    ]
