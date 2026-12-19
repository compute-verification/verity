"""circuit-check's bindings of `operations.optimizer.gradient_clip`, at the smallest statics that run each path."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    """The clip over a strided and a vectorized tensor, a tile lane's 32 squares and a thread's sum of two tile partials."""
    from verity.circuits.defs import bind

    from operations.optimizer import gradient_clip as G

    return [
        bind(G.GradientNormClip, widths=(3, 4)),
        bind(G.GradientNormClipSquares, width=32),
        bind(G.GradientNormClipThread, width=2),
    ]
