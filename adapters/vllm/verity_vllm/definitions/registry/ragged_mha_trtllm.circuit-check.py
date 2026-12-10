"""circuit-check's bindings of `verity_vllm.definitions.registry.ragged_mha_trtllm`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at the served statics: a tile's softmax, a row's end with its lse, and a head, a token and a token
    with context over 129 keys (two tiles), the last three checked as their cut (`head_chain`)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import ragged_mha_trtllm as R

    S = R.RAGGED_MHA_TRTLLM_GLM53
    head = {k: v for k, v in S.items() if k != "NH"}
    return [
        ("RaggedMhaSoftmaxTrtllm_v1", lambda: bind(R.RaggedMhaSoftmaxTrtllm, NVIS=128, FIRST=False, BN=S["BN"],
                                                      SCALE=S["SCALE"])),
        ("RaggedMhaLseEndTrtllm_v1", lambda: bind(R.RaggedMhaLseEndTrtllm, DV=S["DV"], SCALE=S["SCALE"])),
        ("RaggedMhaHeadTrtllm_v1", lambda: bind(R.RaggedMhaHeadTrtllm, T=129, LSE=True, **head)),
        ("RaggedMhaTrtllm_v1", lambda: bind(R.RaggedMhaTrtllm, T=129, LSE=False, **S)),
        ("RaggedMhaContextTrtllm_v1", lambda: bind(R.RaggedMhaContextTrtllm, C=129, T=129, **S)),
    ]
