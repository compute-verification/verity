"""circuit-check's bindings of `operations.training.loss`, at the least width the block kernel runs at (three loads a thread)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.training import loss as L

    return [
        bind(L.LogSoftmaxTileMax, width=12288),
        bind(L.LogSoftmaxTileSumExp, width=12288),
        bind(L.CrossEntropyTargets, width=12288),
        bind(L.CrossEntropyTileBackward, width=12288),
        bind(L.NllLoss, rows=16, width=12288, reduction="mean"),
        bind(L.NllLoss, rows=16, width=12288, reduction="sum"),
        bind(L.NllLossBackward, reduction="mean"),
        bind(L.NllLossBackward, reduction="sum"),
        bind(L.CrossEntropyRow, width=12288),
        bind(L.CrossEntropyRowBackward, width=12288),
    ]


def _reference_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.training import loss as L

    return [bind(L.ReferenceLogSoftmax, width=4, format="f32"), bind(L.ReferenceLogSoftmax, width=4, format="bf16")]
