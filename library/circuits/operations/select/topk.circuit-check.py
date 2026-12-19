"""circuit-check's bindings of `operations.select.topk`, at the smallest statics that run each output, and the counted mask's
cut: the units of a row of 14 keys in blocks of 8 (`topk.mask_units(14, 4, 8)`), a block's count with and without a prefix
and past the row's start, the picks of the first, a middle and the last round, and each block's mask; and the picks and a
block's mask as served, 8 blocks of `topk.BLOCK` keys at k = 2,048."""
from __future__ import annotations

from typing import Any


def _boolean_roots() -> list[Any]:
    from verity.circuits.defs import bind

    from operations.select import topk as T

    return [
        bind(T.TopK, keys=20, k=16, output="mask", counted=False),
        bind(T.TopK, keys=20, k=16, output="mask", counted=True),
        bind(T.TopK, keys=20, k=16, output="row", counted=False),
        bind(T.TopK, keys=16, k=16, output="short_row", counted=False),
        bind(T.TopK, keys=20, k=16, output="check", counted=False),
        bind(T.TopKDigitCount, keys=8, start=0, round=0),
        bind(T.TopKDigitCount, keys=6, start=8, round=1),
        bind(T.TopKDigitCount, keys=6, start=8, round=3),
        *(bind(T.TopKDigitPick, blocks=2, round=i, k=4) for i in (0, 1, 3)),
        bind(T.TopKMaskBlock, keys=8, start=0, k=4),
        bind(T.TopKMaskBlock, keys=6, start=8, k=4),
        *(bind(T.TopKDigitPick, blocks=8, round=i, k=2048) for i in range(T.ROUNDS)),
        bind(T.TopKMaskBlock, keys=T.BLOCK, start=0, k=2048),
        bind(T.TopKMaskBlock, keys=T.BLOCK, start=T.BLOCK, k=2048),
    ]
