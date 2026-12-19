"""`operations.loss.negative_log_likelihood_backward`: its reference against the numpy model of the Definition it replaces,
its gates against its reference, its lowering against the replaced Definition's pinned digests, its launch rule and
refusals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import negative_log_likelihood_backward as L
from operations.loss import negative_log_likelihood_backward_reference as R
from tests.library.circuits import lowering_compare as LC

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
GRADIENT = np.array([0, 0x80000000, 1, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
                     0x3F800000, 0xBF800000, 0x3A000000], np.uint32)
WEIGHT = np.array([0x457F8000, 0x3F800000, 0, 0x45800000, 0x3F800000, 0x7F800000, 0x7F800000, 0x41800000, 0x3F800000,
                   0x3F800000, 0x80000000, 0x7FC00000, 0x45800000], np.uint32)


def _pin(key: str) -> dict:
    return json.loads((OLD / "torch_loss.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.parametrize("aggregation", ["mean", "sum"])
def test_the_gates_and_the_reference_are_the_replaced_numerics(aggregation):
    from op_circuits.numerics import torch_kernels as TK

    want = [TK.nll_loss_backward(a, b, aggregation == "mean") for a, b in zip(GRADIENT, WEIGHT)]
    assert np.array_equal(R.nll_loss_backward(GRADIENT, WEIGHT, aggregation), np.asarray(want, np.uint32))
    args = (GRADIENT, WEIGHT) if aggregation == "mean" else (GRADIENT,)
    got = np.asarray(evaluate_words(bind(L.NegativeLogLikelihoodBackward, aggregation=aggregation), *args), np.uint64).reshape(-1)
    assert np.array_equal(got, np.asarray(want, np.uint64))


@pytest.mark.parametrize("old,aggregation", [("NllLossTorchBackward_v1{MEAN=0}", "sum"), ("NllLossTorchBackward_v1{MEAN=1}", "mean")])
def test_lowering_is_the_replaced_definitions(old, aggregation):
    got = LC.lower(bind(L.NegativeLogLikelihoodBackward, aggregation=aggregation))
    assert (got.ands, got.type) == (_pin(old)["and"], _pin(old)["type"]), old


def test_the_launch_rule_and_the_refusals():
    assert L.launch(device="cuda") == bind(L.NegativeLogLikelihoodBackward, aggregation="mean")
    assert L.launch(device="cuda", reduction=2) == bind(L.NegativeLogLikelihoodBackward, aggregation="sum")
    for kw in ({"device": "cpu"}, {"device": "cuda", "reduction": 0}, {"device": "cuda", "ignore_index": 0}):
        with pytest.raises(ValueError):
            L.launch(**kw)
    with pytest.raises(ValueError):
        bind(L.NegativeLogLikelihoodBackward, aggregation=1).signature()
