"""circuit-check's bindings of `operations.sample.argmax_words`: the select, and a row of four chunks, the last one short."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.sample import argmax_words as T

    return [
        ("TokenSelect_v1", lambda: bind(T.TokenSelect, V=16)),
        ("TokenSelectChunkStep_v1", lambda: bind(T.TokenSelectChunkStep)),
        ("TokenSelectChunk_v2", lambda: bind(T.TokenSelectChunkV2, C=64)),
        ("TokenSelectCombine_v2", lambda: bind(T.TokenSelectCombineV2, V=200, C=64)),
    ]
