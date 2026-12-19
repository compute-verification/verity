"""circuit-check's bindings of `operations.loss.log_softmax`, at the least width the block kernel runs at (three loads a thread)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import log_softmax as L

    return [bind(L.LogSoftmaxTileMax, width=12288), bind(L.LogSoftmaxTileSumExp, width=12288),
            bind(L.LogSoftmaxElement)]


def _reference_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.loss import log_softmax as L

    return [bind(L.ReferenceLogSoftmax, width=4, format="f32"), bind(L.ReferenceLogSoftmax, width=4, format="bf16")]
