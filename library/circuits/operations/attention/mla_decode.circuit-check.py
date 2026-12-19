"""circuit-check's bindings of `operations.attention.mla_decode`, at the smallest statics that run each arm: each routine's row
and pieces, a token of one head under flashmla (one split), its V32 instance (two) and Triton, and flashmla's partial split.
The prefill's tile pair needs more than 6.5 GB at its smallest statics, so it is bound in the tests alone."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import mla_decode as M

    sizes = dict(nope_width=8, rope_width=8, tile=16, step="hopper_wgmma", scale=0.25)
    return [
        bind(M.MlaDecodeRow, routine="flashmla", nope_width=16, rope_width=16, group_size=8),
        bind(M.MlaDecodeRow, routine="flashmla_v32", nope_width=16, rope_width=16, group_size=8),
        bind(M.MlaDecodeRow, routine="flashmla_prefill", nope_width=16, rope_width=16, group_size=8),
        bind(M.MlaDecodeRowValid),
        bind(M.MlaDecodeWorkspaceValid),
        bind(M.MlaDecodeCombine, splits=2, width=1),
        bind(M.MlaDecodeSplitEnd, value_width=16, partial=True),
        bind(M.MlaDecodeCombineWeights, splits=2),
        bind(M.MlaDecodeCombineValues, splits=2, columns=4),
        bind(M.MlaDecodeExponent),
        bind(M.MlaDecodeGate),
        bind(M.MlaDecodeOutput),
        bind(M.MlaDecode, routine="flashmla", heads=1, keys=16, splits=(0, 1), window=16, group_size=8, **sizes),
        bind(M.MlaDecodeSplit, tiles=1, width=16, tile=16, partial=True, step="hopper_wgmma", scale=0.25),
        bind(M.MlaDecode, routine="flashmla_v32", heads=1, keys=32, splits=(0, 1, 2), window=None, group_size=8, **sizes),
        bind(M.MlaDecode, routine="triton", heads=1, keys=20, splits=(0, 1), window=None, group_size=None, nope_width=16,
             rope_width=16, tile=32, step="hopper_wgmma", scale=0.125),
    ]
