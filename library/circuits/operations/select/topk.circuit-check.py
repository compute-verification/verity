"""circuit-check's bindings of `operations.select.topk`, at the smallest statics that run each output."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.select import topk as T

    return [
        bind(T.TopK, N=20, K=16, OUT="mask", COUNTED=False),
        bind(T.TopK, N=20, K=16, OUT="mask", COUNTED=True),
        bind(T.TopK, N=20, K=16, OUT="row", COUNTED=False),
        bind(T.TopK, N=16, K=16, OUT="short_row", COUNTED=False),
        bind(T.TopK, N=20, K=16, OUT="check", COUNTED=False),
    ]
