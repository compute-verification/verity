"""circuit-check's bindings of `operations.softmax_backward`, at 6 (one element a lane)."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import softmax_backward as S

    return [bind(S.SoftmaxBackward, width=6)]
