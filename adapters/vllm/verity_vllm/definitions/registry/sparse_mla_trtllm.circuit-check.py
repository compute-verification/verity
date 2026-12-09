"""circuit-check's bindings of `verity_vllm.definitions.registry.sparse_mla_trtllm`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at the served statics: a tile's scores, softmax and values units, a CTA's end and the
    persistent kernel's, a merge of two CTAs, and a head and a token over 129 keys (two CTAs), the last two checked as their cut
    (`head_chain`)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import sparse_mla_trtllm as X

    S = X.SPARSE_MLA_BLACKWELL_GLM53
    head = {k: S[k] for k in ("DR", "DV", "BN", "DOT", "SCALE")}
    NL = X.WARP_LANES * S["BN"] // 32
    return [
        ("SparseMlaBlackwellDots_v1", lambda: bind(X.SparseMlaBlackwellDots, DR=S["DR"], DV=S["DV"], NK=X.DOT_KEYS, DOT=S["DOT"])),
        ("SparseMlaBlackwellSoftmax_v1", lambda: bind(X.SparseMlaBlackwellSoftmax, NVIS=128, FIRST=False, BN=S["BN"],
                                                      SCALE=S["SCALE"])),
        ("SparseMlaBlackwellValues_v1", lambda: bind(X.SparseMlaBlackwellValues, NVIS=128, FIRST=False, BN=S["BN"], DOT=S["DOT"],
                                                     G=X.cols(S["DV"]), C=1)),
        ("SparseMlaBlackwellSplitEnd_v1", lambda: bind(X.SparseMlaBlackwellSplitEnd, NL=NL, DV=X.cols(S["DV"]))),
        ("SparseMlaBlackwellEnd_v1", lambda: bind(X.SparseMlaBlackwellEnd, NL=NL, DV=X.cols(S["DV"]))),
        ("SparseMlaBlackwellMerge_v1", lambda: bind(X.SparseMlaBlackwellMerge, NSPLIT=2, DV=X.cols(S["DV"]), SCALE=S["SCALE"])),
        ("SparseMlaBlackwellHead_v1", lambda: bind(X.SparseMlaBlackwellHead, T=129, NS=8, **head)),
        ("SparseMlaBlackwell_v1", lambda: bind(X.SparseMlaBlackwell, T=129, NS=8, **S)),
    ]
