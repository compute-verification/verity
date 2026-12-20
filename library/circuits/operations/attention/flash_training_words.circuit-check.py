"""circuit-check's bindings of `operations.attention.flash_training_words`."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations.attention import flash_training_words as W

    return [("FlashTrainingHead_v1", lambda: bind(W.FlashTrainingHead, T=32, D=16, BN=16)),
            ("FlashTrainingSplitHead_v1", lambda: bind(W.FlashTrainingSplitHead, T=64, D=16, BN=16))]
