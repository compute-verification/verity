"""circuit-check's bindings of `operations.attention.mla_decode`, at the smallest statics that run each arm: each routine's row
and pieces, and a token of one head under each routine, flashmla over one split and over two, the prefill over one tile
pair."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import mla_decode as M

    sizes = dict(nope_size=8, rope_size=8, tile=16, instruction="hopper_wgmma")
    return [
        bind(M.MlaDecodeRow, routine="flashmla", nope_size=16, rope_size=16, group_size=8),
        bind(M.MlaDecodeRow, routine="flashmla_v32", nope_size=16, rope_size=16, group_size=8),
        bind(M.MlaDecodeRow, routine="flashmla_prefill", nope_size=16, rope_size=16, group_size=8),
        bind(M.MlaDecodeRowValid),
        bind(M.MlaDecodeWorkspaceValid),
        bind(M.MlaDecodeCombine, splits=2, head_size=1),
        bind(M.MlaDecodeSplitEnd, value_size=16, partial=True),
        bind(M.MlaDecodeCombineWeights, splits=2),
        bind(M.MlaDecodeCombineValues, splits=2, columns=4),
        bind(M.MlaDecodeExponent),
        bind(M.MlaDecodeGate),
        bind(M.MlaDecodeOutput),
        bind(M.MlaDecode, routine="flashmla", heads=1, keys=16, splits=(0, 1), window=16, group_size=8, **sizes),
        bind(M.MlaDecode, routine="flashmla", heads=1, keys=32, splits=(0, 1, 2), window=16, group_size=8, **sizes),
        bind(M.MlaDecode, routine="flashmla_v32", heads=1, keys=32, splits=(0, 1, 2), window=None, group_size=8, **sizes),
        bind(M.MlaDecode, routine="flashmla_prefill", heads=1, keys=32, splits=(0, 2), window=None, group_size=None,
             nope_size=16, rope_size=16, tile=16, instruction="hopper_wgmma"),
        bind(M.MlaDecode, routine="triton", heads=1, keys=20, splits=(0, 1), window=None, group_size=None, nope_size=16,
             rope_size=16, tile=32, instruction="hopper_wgmma"),
    ]
