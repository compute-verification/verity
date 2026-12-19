"""`RotaryEmbedding_v1`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.position import rope as R
from operations.position import rope_reference as REF

RNG = np.random.default_rng(11)
EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F, 0x0001, 0x8001], np.uint16)


def _words(*shape: int) -> np.ndarray:
    w = RNG.integers(0, 1 << 16, size=int(np.prod(shape)), dtype=np.uint16)
    w[:len(EDGES)] = EDGES[:w.size]
    return RNG.permutation(w).reshape(shape)


@pytest.mark.parametrize("pairing,routine", [("halves", "vllm"), ("interleaved", "vllm"), ("halves", "inductor")])
def test_gates_are_the_reference(pairing, routine):
    n, heads, width = 32, 2, 8
    x, cs = _words(n, heads, width), _words(n, width)
    t = bind(R.RotaryEmbedding, heads=heads, width=width, pairing=pairing, routine=routine, norm=None)
    assert np.array_equal(evaluate_words(t, x, cs), REF.rotary_embedding(x, cs, pairing=pairing, routine=routine))


def test_qk_norm_gates_are_the_reference():
    n, D = 4, 64
    x, cs, w = _words(n, 1, D), _words(n, D), _words(D)
    x = (x & 0x8FFF) | 0x3000
    eps = int(np.float32(1e-6).view(np.uint32))
    t = bind(R.RotaryEmbedding, heads=1, width=D, pairing="halves", routine="inductor", norm=(1, 64, 1))
    got = evaluate_words(t, x, np.broadcast_to(w, (n, D)).copy(), np.full(n, eps, dtype=np.uint32), cs)
    want = REF.rotary_embedding(x, cs, pairing="halves", routine="inductor", norm=(1, 64, 1), weight=w, eps=eps)
    assert np.array_equal(got, want)


def test_launch():
    assert R.launch(routine="vllm", heads=4, head_dim=64, rotary_dim=64, is_neox=False) == dict(
        heads=4, width=64, pairing="interleaved", routine="vllm", norm=None)
    with pytest.raises(ValueError):
        R.launch(routine="inductor", heads=4, head_dim=64, rotary_dim=64, is_neox=False)
    with pytest.raises(ValueError):
        R.launch(routine="vllm", heads=4, head_dim=128, rotary_dim=64, is_neox=True)
