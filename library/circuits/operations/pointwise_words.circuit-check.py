"""circuit-check's bindings of `operations.pointwise_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations import pointwise_words as P

    return [("ResidualAdd_v1", lambda: bind(P.ResidualAdd, N=16)), ("Bf16MulScalarTensor_v1", lambda: bind(P.Bf16MulScalarTensor, N=16))]
