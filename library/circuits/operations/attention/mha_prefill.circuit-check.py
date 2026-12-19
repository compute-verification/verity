"""circuit-check's bindings of `operations.attention.mha_prefill`, for each kernel: a tile's softmax and a row's end with its lse
at the served statics, and a head, a token and a token with context over 129 keys (two tiles), checked as their cut (`units`),
the token of one head: eight heads' keys are past circuit-check's input budget."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean.gemm import HopperBF16WgmmaDot16

    from operations.attention import mha_prefill as M

    S = {"DN": 192, "DR": 64, "DV": 256, "BN": 128, "DOT": HopperBF16WgmmaDot16, "SCALE": 0.0625}
    roots = []
    for impl in M.IMPLS:
        roots += [
            bind(M.MhaPrefillSoftmax, IMPL=impl, NVIS=128, FIRST=False, BN=128, SCALE=S["SCALE"]),
            bind(M.MhaPrefillEnd, IMPL=impl, DV=S["DV"], SCALE=S["SCALE"], LSE=True),
            bind(M.MhaPrefillHead, IMPL=impl, T=129, LSE=True, **S),
            bind(M.MhaPrefill, IMPL=impl, C=None, T=129, NH=1, LSE=False, **S),
            bind(M.MhaPrefill, IMPL=impl, C=129, T=129, NH=1, LSE=False, **S),
        ]
    return roots
