"""`GatedActivation_v1`: its gates against its reference."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.activation import gated as G
from operations.activation import gated_reference as R

RNG = np.random.default_rng(7)


def _words(n: int) -> np.ndarray:
    w = RNG.integers(0, 1 << 16, size=n, dtype=np.uint16)
    edges = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x3F80, 0xBF80, 0xC2B2, 0xC2C0, 0x0001, 0x8001], np.uint16)
    return np.concatenate([edges, w[len(edges):]])


@pytest.mark.parametrize("act,math,up", [("silu", "correctly_rounded", True), ("silu", "cuda_expf", True), ("gelu_tanh", "cuda", True),
                                         ("gelu_erf", "cuda", False)])
def test_gates_are_the_reference(act, math, up):
    n, I = 64, 8
    g, u = _words(n * I).reshape(n, I), _words(n * I)[::-1].reshape(n, I)
    t = bind(G.GatedActivation, width=I, activation=act, routine=math, gated=up, quantization=None)
    got = evaluate_words(t, g, u) if up else evaluate_words(t, g)
    assert np.array_equal(got, R.gated_activation(act, math, g, u if up else None))


