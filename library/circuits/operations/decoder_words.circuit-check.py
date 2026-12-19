"""circuit-check's bindings of `operations.decoder_words`: the request at the tiny configurations, with and without a QKV bias."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind
    from verity.circuits.tiny import TINY, TINY_NOBIAS

    from operations import decoder_words as D

    return [
        ("Serve_v1", lambda: bind(D.Serve, C=TINY, LP=3, STEPS=2)),
        ("Serve_v1-nobias", lambda: bind(D.Serve, C=TINY_NOBIAS, LP=2, STEPS=1)),
    ]
