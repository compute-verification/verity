"""circuit-check's bindings of `operations.position.rope_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.position.rope_words import RoPE

    return [("RoPE_v1", lambda: bind(RoPE, NHEADS=2, D=8))]
