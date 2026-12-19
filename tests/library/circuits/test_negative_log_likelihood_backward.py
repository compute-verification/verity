"""`operations.loss.negative_log_likelihood_backward`: its gates against its reference, its launch rule and refusals."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import negative_log_likelihood_backward as L
from operations.loss import negative_log_likelihood_backward_reference as R

GRADIENT = np.array([0, 0x80000000, 1, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
                     0x3F800000, 0xBF800000, 0x3A000000], np.uint32)
WEIGHT = np.array([0x457F8000, 0x3F800000, 0, 0x45800000, 0x3F800000, 0x7F800000, 0x7F800000, 0x41800000, 0x3F800000,
                   0x3F800000, 0x80000000, 0x7FC00000, 0x45800000], np.uint32)


@pytest.mark.parametrize("aggregation", ["mean", "sum"])
def test_the_gates_are_the_reference(aggregation):
    want = R.nll_loss_backward(GRADIENT, WEIGHT, aggregation)
    args = (GRADIENT, WEIGHT) if aggregation == "mean" else (GRADIENT,)
    got = np.asarray(evaluate_words(bind(L.NegativeLogLikelihoodBackward, aggregation=aggregation), *args), np.uint64).reshape(-1)
    assert np.array_equal(got, np.asarray(want, np.uint64))


def test_the_launch_rule_and_the_refusals():
    assert L.launch(device="cuda") == bind(L.NegativeLogLikelihoodBackward, aggregation="mean")
    assert L.launch(device="cuda", reduction=2) == bind(L.NegativeLogLikelihoodBackward, aggregation="sum")
    for kw in ({"device": "cpu"}, {"device": "cuda", "reduction": 0}, {"device": "cuda", "ignore_index": 0}):
        with pytest.raises(ValueError):
            L.launch(**kw)
    with pytest.raises(ValueError):
        bind(L.NegativeLogLikelihoodBackward, aggregation=1).signature()
