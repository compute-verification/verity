"""`LayerNorm_v1`: its gates against its reference, and its launch rule. Its circuit is the lift of the old word
Definition with eps an input (`lowering_compare` 'sigma:LayerNormAten_v2{N=4}' 'LayerNorm_v1{width=4}')."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.numerics import torch_kernels as TK
from operations.norm import layer as L
from operations.norm import layer_reference as REF

EPS = 0x3727C5AC
EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x0001, 0x8001], np.uint16)


def _words(rng, *shape: int, raw: float = 0.02) -> np.ndarray:
    n = int(np.prod(shape))
    v = (rng.standard_normal(n) * np.exp2(rng.integers(-6, 7, n))).astype(np.float32)
    out = TK.bf16(v.view(np.uint32)).astype(np.uint16)
    pick = rng.random(n)
    out = np.where(pick < raw / 2, rng.integers(0, 1 << 16, n).astype(np.uint16), out)
    return np.where(pick > 1 - raw / 2, EDGES[rng.integers(0, len(EDGES), n)], out).reshape(shape)


def test_gates_are_the_reference():
    rng = np.random.default_rng(4)
    x, w, b = _words(rng, 32, 4, raw=0.2), _words(rng, 32, 4), _words(rng, 32, 4)
    got = evaluate_words(bind(L.LayerNorm, width=4), x, w, b, np.full(32, EPS, np.uint32))
    assert np.array_equal(got, np.stack([REF.layer_norm(x[i:i + 1], w[i], b[i], EPS)[0] for i in range(32)]))


def test_launch():
    assert L.launch([(8, 768), (768,), (768,)], ("bf16",) * 3) == {"width": 768}
    bad = [([(8, 6), (6,), (6,)], ("bf16",) * 3), ([(8, 8), (8,)], ("bf16",) * 2), ([(8, 8), (8,), (8,)], ("f32",) * 3)]
    for shapes, dtypes in bad:
        with pytest.raises(ValueError):
            L.launch(shapes, dtypes)
