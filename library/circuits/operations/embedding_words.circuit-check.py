"""circuit-check's bindings of `operations.embedding_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.embedding_words import Embedding

    return [("Embedding_v1", lambda: bind(Embedding, V=16, H=4))]
