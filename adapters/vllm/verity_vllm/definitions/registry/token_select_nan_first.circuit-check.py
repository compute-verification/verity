"""circuit-check's bindings of `verity_vllm.definitions.registry.token_select_nan_first`'s Definitions, in `circuit_check.targets`'
forms (`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """The NaN test, the step, a chunk of `dead_free.CHUNK` logits and one of 3, the select at V = 200 (four chunks, the last one
    short) with its combine there, and at GLM-5.3's vocabulary (V = 154,880, 2,420 chunks) the select and its combine: the select
    is over `targets.MAX_GATES`, so ``--all`` checks its combine at the served V."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import dead_free as DF
    from verity_vllm.definitions.registry import token_select_nan_first as N

    glm53_v = 154880
    return [
        ("Bf16IsNan_v1", lambda: N.Bf16IsNan),
        ("TokenSelectNanFirstChunkStep_v1", lambda: N.TokenSelectNanFirstChunkStep),
        ("TokenSelectNanFirstChunk_v1", lambda: bind(N.TokenSelectNanFirstChunk, C=DF.CHUNK)),
        ("TokenSelectNanFirstChunk_v1-short", lambda: bind(N.TokenSelectNanFirstChunk, C=3)),
        ("TokenSelectNanFirstCombine_v1", lambda: bind(N.TokenSelectNanFirstCombine, V=200, C=DF.CHUNK)),
        ("TokenSelectNanFirst_v1", lambda: bind(N.TokenSelectNanFirst, V=200)),
        ("TokenSelectNanFirstCombine_v1-glm53", lambda: bind(N.TokenSelectNanFirstCombine, V=glm53_v, C=DF.CHUNK)),
        ("TokenSelectNanFirst_v1-glm53", lambda: bind(N.TokenSelectNanFirst, V=glm53_v)),
    ]
