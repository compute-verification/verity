"""circuit-check's bindings of `operations.linear.matmul_words`, at two k16 steps."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.linear import matmul_words as M

    return [("Gemm_v1", lambda: bind(M.Gemm, K=32, N=3)), ("BiasAdd_v1", lambda: bind(M.BiasAdd, N=3))]
