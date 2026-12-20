"""circuit-check's bindings of `operations.attention.flash_backward_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.attention import flash_backward_words as W

    return [("FlashTrainingBackwardHead_v1", lambda: bind(W.FlashTrainingBackwardHead, T=32, D=32, BM=16, BN=16, NS=2))]
