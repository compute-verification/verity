"""circuit-check's bindings of `operations.select.topk`, at the smallest statics that run each output."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.select import topk as T

    return [
        bind(T.TopK, keys=20, k=16, output="mask", counted=False),
        bind(T.TopK, keys=20, k=16, output="mask", counted=True),
        bind(T.TopK, keys=20, k=16, output="row", counted=False),
        bind(T.TopK, keys=20, k=16, output="members", counted=False),
        bind(T.TopK, keys=16, k=16, output="short_row", counted=False),
        bind(T.TopK, keys=20, k=16, output="check", counted=False),
    ]
