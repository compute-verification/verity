"""circuit-check's bindings of `verity_vllm.definitions.registry.sparse_mla_trtllm`'s Definitions, in `circuit_check.targets`' forms
(`circuit_check.sidecars`)."""
from __future__ import annotations

from typing import Any, Callable


def _model_roots() -> list[tuple[str, Callable[[], Any]]]:
    """This module's Definitions at the served statics: a CTA's later full tile, a row of 129 keys over two CTAs and its merge,
    the persistent kernel's end, and a token over 129 keys."""
    from verity.circuits.defs import bind

    from verity_vllm.definitions.registry import sparse_mla_trtllm as X

    S = X.SPARSE_MLA_BLACKWELL_GLM53
    head = {k: S[k] for k in ("DR", "DV", "BN", "DOT", "SCALE")}
    NL = X.WARP_LANES * S["BN"] // 32
    return [
        ("SparseMlaBlackwellTile_v1", lambda: bind(X.SparseMlaBlackwellTile, NVIS=128, FIRST=False, **head)),
        ("SparseMlaBlackwellSplitEnd_v1", lambda: bind(X.SparseMlaBlackwellSplitEnd, NL=NL, DV=S["DV"])),
        ("SparseMlaBlackwellEnd_v1", lambda: bind(X.SparseMlaBlackwellEnd, NL=NL, DV=S["DV"])),
        ("SparseMlaBlackwellMerge_v1", lambda: bind(X.SparseMlaBlackwellMerge, NSPLIT=2, DV=S["DV"], SCALE=S["SCALE"])),
        ("SparseMlaBlackwellHead_v1", lambda: bind(X.SparseMlaBlackwellHead, T=129, NS=8, **head)),
        ("SparseMlaBlackwell_v1", lambda: bind(X.SparseMlaBlackwell, T=129, NS=8, **S)),
    ]
