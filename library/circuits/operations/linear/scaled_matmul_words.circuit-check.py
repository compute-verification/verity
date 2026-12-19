"""circuit-check's bindings of `operations.linear.scaled_matmul_words`, at two tiles of two steps."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.linear.scaled_matmul_words import ScaledMmFp8BlockCoordinate

    return [("ScaledMmFp8BlockCoordinate_v1", lambda: bind(ScaledMmFp8BlockCoordinate, K=128, G=64))]
