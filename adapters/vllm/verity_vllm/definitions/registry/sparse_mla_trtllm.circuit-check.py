"""circuit-check's bindings of `verity_vllm.definitions.registry.sparse_mla_trtllm`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at the served statics, on the bf16 and the FP8 cache: a tile's scores, softmax and values
    units, a CTA's end and the persistent kernel's, a merge of two CTAs, and a head and a token over 129 keys (two CTAs), the
    last two checked as their cut (`head_chain`)."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import sparse_mla_trtllm as X

    S = X.SPARSE_MLA_BLACKWELL_GLM53
    head = {k: S[k] for k in ("DR", "DV", "BN", "DOT", "SCALE")}
    E = X.SPARSE_MLA_BLACKWELL_E4M3_GLM53
    head8 = {k: E[k] for k in ("DR", "DV", "BN", "DOT", "SCALE", "OSCALE")}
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
        ("SparseMlaBlackwellE4m3Dots_v1", lambda: bind(X.SparseMlaBlackwellE4m3Dots, DR=E["DR"], DV=E["DV"], NK=X.DOT_KEYS,
                                                       DOT=E["DOT"])),
        ("SparseMlaBlackwellE4m3Softmax_v1", lambda: bind(X.SparseMlaBlackwellE4m3Softmax, NVIS=128, FIRST=False, BN=E["BN"],
                                                          SCALE=E["SCALE"])),
        ("SparseMlaBlackwellE4m3Values_v1", lambda: bind(X.SparseMlaBlackwellE4m3Values, NVIS=128, FIRST=False, BN=E["BN"],
                                                         DOT=E["DOT"], G=X.cols(E["DV"]), C=1)),
        ("SparseMlaBlackwellE4m3SplitEnd_v1", lambda: bind(X.SparseMlaBlackwellE4m3SplitEnd, NL=NL, DV=X.cols(E["DV"]),
                                                           OSCALE=E["OSCALE"])),
        ("SparseMlaBlackwellE4m3End_v1", lambda: bind(X.SparseMlaBlackwellE4m3End, NL=NL, DV=X.cols(E["DV"]), OSCALE=E["OSCALE"])),
        ("SparseMlaBlackwellE4m3Merge_v1", lambda: bind(X.SparseMlaBlackwellE4m3Merge, NSPLIT=2, DV=X.cols(E["DV"]),
                                                        SCALE=E["SCALE"])),
        ("SparseMlaBlackwellE4m3Head_v1", lambda: bind(X.SparseMlaBlackwellE4m3Head, T=129, NS=8, **head8)),
        ("SparseMlaBlackwellE4m3_v1", lambda: bind(X.SparseMlaBlackwellE4m3, T=129, NS=8, **E)),
    ]
