"""circuit-check's bindings of `operations.sample.select_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.sample import select_words as W

    return [("TokenSelect_v4", lambda: bind(W.TokenSelectV4, V=130)),
            ("GumbelTopPTokenSelect_v3", lambda: bind(W.GumbelTopPTokenSelectV3, V=8, S=1))]
