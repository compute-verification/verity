"""circuit-check's bindings of `verity_vllm.definitions.registry.masked_mha_fa4`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at the served statics: the emulated ex2, a block's softmax, a row's end with its lse, and a head, a
    token and a token with context over 129 keys (two blocks), the last three checked as their cut (`head_chain`)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import masked_mha_fa4 as F

    S = F.MASKED_MHA_FA4_GLM53
    head = {k: v for k, v in S.items() if k != "NH"}
    return [
        ("Ex2Poly3_v1", lambda: F.Ex2Poly3),
        ("MaskedMhaSoftmaxFa4_v1", lambda: bind(F.MaskedMhaSoftmaxFa4, NVIS=128, FIRST=False, BN=S["BN"],
                                                      SCALE=S["SCALE"])),
        ("MaskedMhaEndFa4_v1", lambda: bind(F.MaskedMhaEndFa4, DV=S["DV"], SCALE=S["SCALE"], LSE=True)),
        ("MaskedMhaHeadFa4_v1", lambda: bind(F.MaskedMhaHeadFa4, T=129, LSE=True, **head)),
        ("MaskedMhaFa4_v1", lambda: bind(F.MaskedMhaFa4, T=129, LSE=False, **S)),
        ("MaskedMhaContextFa4_v1", lambda: bind(F.MaskedMhaContextFa4, C=129, T=129, **S)),
    ]
