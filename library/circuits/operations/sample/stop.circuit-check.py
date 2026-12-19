"""circuit-check's bindings of `operations.sample.stop`, at the smallest statics that run each output."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.sample import stop as S

    return [
        bind(S.StoppingRule, length=4, stop_count=1, output="pair"),
        bind(S.StoppingRule, length=5, stop_count=2, output="pair"),
        bind(S.StoppingRule, length=32, stop_count=3, output="pair"),
        bind(S.StoppingRule, length=4, stop_count=1, output="packed"),
        bind(S.StoppingRule, length=5, stop_count=2, output="packed"),
        bind(S.StoppingCheck, length=4, stops=(2, 7), max_tokens=16, prompt_length=3, model_length=64, finish=1),
    ]
