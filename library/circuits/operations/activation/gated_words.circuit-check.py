"""circuit-check's bindings of `operations.activation.gated_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.activation import gated_words as G

    return [("SiluMul_v1", lambda: bind(G.SiluMulV1, I=8)), ("SiluMul_v2", lambda: bind(G.SiluMul, I=8))]
