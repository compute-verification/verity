"""circuit-check's bindings of `verity_vllm.definitions.registry.trtllm_moe`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at GLM-5.3's served statics (E = 256, top-8, x2.5; a TP8 rank's I = 256), and small ones."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import trtllm_moe as TM

    return [
        ("TrtllmRouter_v1", lambda: bind(TM.TrtllmRouter, E=256, TOPK=8, SCALE=2.5)),
        ("TrtllmRouter_v1/small", lambda: bind(TM.TrtllmRouter, E=16, TOPK=4, SCALE=1.0)),
        ("TrtllmSwigluFp8Block_v1", lambda: bind(TM.TrtllmSwigluFp8Block, I=256)),
        ("TrtllmSwigluFp8Group_v1", lambda: bind(TM.TrtllmSwigluFp8Group)),
        ("TrtllmFinalize_v1", lambda: bind(TM.TrtllmFinalize, K=8)),
    ]
