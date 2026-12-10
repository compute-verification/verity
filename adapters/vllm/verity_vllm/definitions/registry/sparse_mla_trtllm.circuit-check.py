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

    S = X.SPARSE_MLA_TRTLLM_GLM53
    head = {k: S[k] for k in ("DR", "DV", "BN", "DOT", "SCALE")}
    E = X.SPARSE_MLA_E4M3_TRTLLM_GLM53
    head8 = {k: E[k] for k in ("DR", "DV", "BN", "DOT", "SCALE", "OSCALE")}
    NL = X.WARP_LANES * S["BN"] // 32
    return [
        ("SparseMlaDotsTrtllm_v1", lambda: bind(X.SparseMlaDotsTrtllm, DR=S["DR"], DV=S["DV"], NK=X.DOT_KEYS, DOT=S["DOT"])),
        ("SparseMlaSoftmaxTrtllm_v1", lambda: bind(X.SparseMlaSoftmaxTrtllm, NVIS=128, FIRST=False, BN=S["BN"],
                                                      SCALE=S["SCALE"])),
        ("SparseMlaValuesTrtllm_v1", lambda: bind(X.SparseMlaValuesTrtllm, NVIS=128, FIRST=False, BN=S["BN"], DOT=S["DOT"],
                                                     G=X.cols(S["DV"]), C=1)),
        ("SparseMlaSplitEndTrtllm_v1", lambda: bind(X.SparseMlaSplitEndTrtllm, NL=NL, DV=X.cols(S["DV"]))),
        ("SparseMlaEndTrtllm_v1", lambda: bind(X.SparseMlaEndTrtllm, NL=NL, DV=X.cols(S["DV"]))),
        ("SparseMlaMergeTrtllm_v1", lambda: bind(X.SparseMlaMergeTrtllm, NSPLIT=2, DV=X.cols(S["DV"]), SCALE=S["SCALE"])),
        ("SparseMlaHeadTrtllm_v1", lambda: bind(X.SparseMlaHeadTrtllm, T=129, NS=8, **head)),
        ("SparseMlaTrtllm_v1", lambda: bind(X.SparseMlaTrtllm, T=129, NS=8, **S)),
        ("SparseMlaE4m3DotsTrtllm_v1", lambda: bind(X.SparseMlaE4m3DotsTrtllm, DR=E["DR"], DV=E["DV"], NK=X.DOT_KEYS,
                                                       DOT=E["DOT"])),
        ("SparseMlaE4m3SoftmaxTrtllm_v1", lambda: bind(X.SparseMlaE4m3SoftmaxTrtllm, NVIS=128, FIRST=False, BN=E["BN"],
                                                          SCALE=E["SCALE"])),
        ("SparseMlaE4m3ValuesTrtllm_v1", lambda: bind(X.SparseMlaE4m3ValuesTrtllm, NVIS=128, FIRST=False, BN=E["BN"],
                                                         DOT=E["DOT"], G=X.cols(E["DV"]), C=1)),
        ("SparseMlaE4m3SplitEndTrtllm_v1", lambda: bind(X.SparseMlaE4m3SplitEndTrtllm, NL=NL, DV=X.cols(E["DV"]),
                                                           OSCALE=E["OSCALE"])),
        ("SparseMlaE4m3EndTrtllm_v1", lambda: bind(X.SparseMlaE4m3EndTrtllm, NL=NL, DV=X.cols(E["DV"]), OSCALE=E["OSCALE"])),
        ("SparseMlaE4m3MergeTrtllm_v1", lambda: bind(X.SparseMlaE4m3MergeTrtllm, NSPLIT=2, DV=X.cols(E["DV"]),
                                                        SCALE=E["SCALE"])),
        ("SparseMlaE4m3HeadTrtllm_v1", lambda: bind(X.SparseMlaE4m3HeadTrtllm, T=129, NS=8, **head8)),
        ("SparseMlaE4m3Trtllm_v1", lambda: bind(X.SparseMlaE4m3Trtllm, T=129, NS=8, **E)),
    ]
