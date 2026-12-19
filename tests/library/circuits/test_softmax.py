"""`operations.softmax` and `softmax_backward`: the gates against the references, and the refused widths."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations import softmax as S
from operations import softmax_backward as SB
from operations import softmax_backward_reference as RB
from operations import softmax_reference as R

RNG = np.random.default_rng(3)


def _f32(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape).astype(np.float32).view(np.uint32).astype(np.uint64)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_warp_gates_are_the_reference():
    x = _f32(2, 2)
    got = evaluate_words(bind(S.Softmax, width=2), x)
    assert [_ints(r) for r in got] == [R.softmax_warp(r.tolist()) for r in x]


def test_the_backward_gates_are_the_reference():
    g, y = _f32(2, 2), np.array([R.softmax_warp(r.tolist()) for r in _f32(2, 2)], np.uint64)
    got = evaluate_words(bind(SB.SoftmaxBackward, width=2), g, y)
    assert [_ints(r) for r in got] == [RB.softmax_backward(a.tolist(), b.tolist()) for a, b in zip(g, y)]


def test_the_widths_between_the_kernels_are_refused():
    for width in (2049, 12252, 12257):
        with pytest.raises(ValueError):
            bind(S.Softmax, width=width).signature()
