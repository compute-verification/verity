"""circuit-check's bindings of `operations.attention.mha_prefill`, for each kernel: a first tile of five keys, whose gates are
pinned; a tile's softmax and a row's end with its lse at the served statics; and a head, a token in each rope layout and a
token with context over 129 keys (two tiles), checked as their cut (`units`), the token of one head: eight heads' keys are
past circuit-check's input budget. And flash_attention_4's row end at width 16, pinned."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind
    from verity.circuits.ops.boolean.gemm import HopperBF16WgmmaDot16

    from operations.attention import mha_prefill as M

    S = {"nope_width": 192, "rope_width": 64, "value_width": 256, "tile": 128, "step": HopperBF16WgmmaDot16, "scale": 0.0625}
    roots = []
    for routine in M.ROUTINES:
        roots += [
            bind(M.MultiHeadAttentionPrefillTile, routine=routine, visible=5, first=True, tile=128, scale=S["scale"]),
            bind(M.MultiHeadAttentionPrefillTile, routine=routine, visible=128, first=False, tile=128, scale=S["scale"]),
            bind(M.MultiHeadAttentionPrefillRow, routine=routine, value_width=S["value_width"], scale=S["scale"], lse=True),
            bind(M.MultiHeadAttentionPrefillHead, routine=routine, keys=129, lse=True, **S),
            *[bind(M.MultiHeadAttentionPrefill, routine=routine, context=None, keys=129, heads=1, lse=False, rope_layout=layout, **S)
              for layout in M.ROPE_LAYOUTS],
            bind(M.MultiHeadAttentionPrefill, routine=routine, context=129, keys=129, heads=1, lse=False, rope_layout="joined", **S),
        ]
    return roots + [bind(M.MultiHeadAttentionPrefillRow, routine="flash_attention_4", value_width=16, scale=S["scale"], lse=False)]
