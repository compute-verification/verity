"""circuit-check's bindings of `operations.attention.mla_decode`, at the smallest statics that run each arm: a row and its
validity, the combine of two splits, and a token of one head over one split and over two."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.attention import mla_decode as M

    token = dict(routine="flashmla", heads=1, window=16, nope_size=8, rope_size=8, group_size=8, tile=16, instruction="hopper_wgmma")
    return [
        bind(M.MlaDecodeRow, nope_size=16, rope_size=16, group_size=8),
        bind(M.MlaDecodeRowValid),
        bind(M.MlaDecodeCombine, splits=2, head_size=1),
        bind(M.MlaDecode, splits=(0, 1), **token),
        bind(M.MlaDecode, splits=(0, 1, 2), **token),
    ]
