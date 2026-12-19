"""circuit-check's bindings of `operations.attention.flash_words`: each version over two blocks, the first one short."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.mufu import Fa2InvSum
    from verity.circuits.ops.prims import HopperBF16WgmmaDot16

    from operations.attention import flash_words as A

    fa2 = {"D": 16, "BN": 32, "DOT": HopperBF16WgmmaDot16, "INV": Fa2InvSum}
    return [
        ("Attention_v1", lambda: bind(A.Attention, T=72, NH=2, KVH=1, D=16)),
        ("Attention_v3", lambda: bind(A.AttentionV3, T=40, NH=2, KVH=1, D=16, BN=32)),
        ("Attention_v2", lambda: bind(A.AttentionV2, T=40, NH=2, KVH=1, D=16, BN=32, DOT=HopperBF16WgmmaDot16, INV=A.Fa3InvSum)),
        ("Attention_v18", lambda: bind(A.AttentionV18, T=48, NH=2, KVH=1, MASKED_FROM=1, **fa2)),
        ("Attention_v18-padded", lambda: bind(A.AttentionV18, T=40, NH=2, KVH=1, MASKED_FROM=0, **fa2)),
    ]
