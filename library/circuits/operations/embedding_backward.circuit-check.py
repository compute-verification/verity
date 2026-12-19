"""circuit-check's bindings of `operations.embedding_backward`: the bf16 gradient's inner Calls at both routines, whose bodies
reach every bf16 Call, and the f32 gradient on each routine (feature_kernel at 40 tokens of 9 rows and 3 features, partial_sums
at the least token count it runs at, 3073 tokens of 2 rows and 1 feature), whose bodies reach every F32 Call."""
from __future__ import annotations

from typing import Any, Callable


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations import embedding_backward as E

    return [
        bind(E.TokenEmbeddingBackwardSort, tokens=40, rows=9, width=3),
        bind(E.TokenEmbeddingBackwardRoute, tokens=40, rows=9, width=3),
        bind(E.TokenEmbeddingBackwardFlags, tokens=12, rows=9, position_width=4, routine="partial_sums"),
        bind(E.TokenEmbeddingBackwardFlags, tokens=40, rows=9, position_width=6, routine="feature_kernel"),
        bind(E.TokenEmbeddingBackwardFlagsElement, rows=2, position_width=12, routine="partial_sums"),
        bind(E.TokenEmbeddingBackwardSum, tokens=12, routine="partial_sums"),
        bind(E.TokenEmbeddingBackwardSum, tokens=12, routine="feature_kernel"),
        bind(E.TokenEmbeddingBackwardSwap, key_width=14, width=1),
        bind(E.TokenEmbeddingBackwardKey, rows=2),
        bind(E.TokenEmbeddingBackwardSlot, width=1),
        *(bind(E.TokenEmbeddingBackwardMove, shift_width=14, width=1, bit=j) for j in range(12)),
        *(bind(E.TokenEmbeddingBackwardMove, shift_width=2, width=1, bit=j) for j in range(2)),
    ]


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind

    from operations import embedding_backward as E

    return [
        ("TokenEmbeddingBackward_v1/f32", lambda: bind(E.TokenEmbeddingBackward, tokens=40, rows=9, width=3, format="f32",
                                                        routine="feature_kernel")),
        ("TokenEmbeddingBackward_v1/f32/partial_sums",
         lambda: bind(E.TokenEmbeddingBackward, tokens=3073, rows=2, width=1, format="f32", routine="partial_sums")),
    ]
