"""`operations.softmax` and `softmax_backward`: the references against the replaced twin, the gates against the references,
and the block kernel's pieces' lowering against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations import softmax as S
from operations import softmax_backward as SB
from operations import softmax_backward_reference as RB
from operations import softmax_reference as R
from tests.library.circuits import lowering_compare as L
from tests.library.circuits import torch_sampler_twins as TW

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(3)


def _f32(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape).astype(np.float32).view(np.uint32).astype(np.uint64)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_block_reference_is_the_replaced_twin():
    x = RNG.normal(scale=4, size=(2, 12256 + 4 * 37)).astype(np.float32).view(np.uint32)
    x[0, 5] = 0xFF800000
    assert np.array_equal(R.softmax(x), TW.softmax_rows(x))


def test_the_warp_gates_are_the_reference():
    x = _f32(2, 2)
    got = evaluate_words(bind(S.Softmax, width=2), x)
    assert [_ints(r) for r in got] == [R.softmax_warp(r.tolist()) for r in x]


def test_the_backward_gates_are_the_reference():
    g, y = _f32(2, 2), np.array([R.softmax_warp(r.tolist()) for r in _f32(2, 2)], np.uint64)
    got = evaluate_words(bind(SB.SoftmaxBackward, width=2), g, y)
    assert [_ints(r) for r in got] == [RB.softmax_backward(a.tolist(), b.tolist()) for a, b in zip(g, y)]


@pytest.mark.parametrize("old,new", [
    ("SoftmaxF32MaxStep_v1", bind(S.SoftmaxStep, fold="max")),
    ("SoftmaxF32LaneMax_v1{KL=2,T=3}", bind(S.SoftmaxLane, vectors=2, tail=3, fold="max")),
])
def test_lowering_is_the_replaced_definitions(old, new):
    pin = json.loads((OLD / "torch_sampler.circuit-check.json").read_text())["definitions"][old]
    got = L.lower(new)
    assert (got.ands, got.type) == (pin["and"], pin["type"])


def test_the_widths_between_the_kernels_are_refused():
    for width in (2049, 12252, 12257):
        with pytest.raises(ValueError):
            bind(S.Softmax, width=width).signature()
