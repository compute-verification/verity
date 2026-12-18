"""The PoUW row Definitions (`pouw_rows`): the fused row is the bias add after the row, word for word."""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate

from op_circuits.registry import b1, pouw_rows

K, NQ = 64, 64


def test_the_fused_row_is_bias_add_after_the_row_bit_for_bit():
    rng = np.random.default_rng(4)
    fused, row, add = bind(pouw_rows.NcpLinearRowBias, K=K, N=NQ), bind(pouw_rows.NcpLinearRow, K=K, N=NQ), bind(b1.BiasAdd, N=NQ)

    def bf16(n, scale):
        return (np.asarray(rng.standard_normal(n) * scale, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    for scale in (1e-3, 1.0, 50.0, 1e-39, 0.0):
        x, w = bf16(K, scale), bf16(NQ * K, 0.5)
        biases: tuple[np.ndarray, ...] = (bf16(NQ, 1.0), np.full(NQ, 0x8000, np.uint16), np.zeros(NQ, np.uint16))
        for b in biases:
            got = list(evaluate(fused, [int(v) for v in x], [int(v) for v in w], [int(v) for v in b]))
            assert got == list(evaluate(add, list(evaluate(row, [int(v) for v in x], [int(v) for v in w])), [int(v) for v in b])), scale
