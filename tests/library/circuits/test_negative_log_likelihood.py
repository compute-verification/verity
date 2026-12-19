"""`operations.loss.negative_log_likelihood`: its reference against the numpy model of the Definition it replaces, its gates
against its reference, its lowering against the replaced Definition's pinned digests, its launch rule and refusals."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.loss import negative_log_likelihood as L
from operations.loss import negative_log_likelihood_reference as R
from tests.library.circuits import lowering_compare as LC

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
V = 12288
INVALID = 0xFFFFFF9C


def _pin(key: str) -> dict:
    return json.loads((OLD / "torch_loss.circuit-check.json").read_text())["definitions"][key]


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def _inputs(rng, rows: int, sets: int = 4):
    lp = -np.asarray(rng.uniform(0, 12, (sets, rows)), np.float32).view(np.uint32) & 0xFFFFFFFF
    lp[1, 3], lp[2] = 0x7FC00000, 0x80000000
    t = rng.integers(0, V, (sets, rows)).astype(np.uint32)
    t[:, ::7], t[:, 1], t[-1] = INVALID, V, INVALID
    return lp, t


@pytest.mark.parametrize("aggregation", L.AGGREGATIONS)
def test_the_reference_is_the_replaced_numerics(aggregation):
    from op_circuits.numerics import torch_kernels as TK

    lp, t = _inputs(np.random.default_rng(1), 40)
    _same(R.nll_loss(lp, t, V, aggregation), [TK.nll_loss(a, b, V, aggregation == "mean") for a, b in zip(lp, t)])


@pytest.mark.parametrize("aggregation", L.AGGREGATIONS)
def test_the_gates_are_the_reference(aggregation):
    lp, t = _inputs(np.random.default_rng(4), 16)
    _same(evaluate_words(bind(L.NegativeLogLikelihood, rows=16, width=V, aggregation=aggregation), lp, t), R.nll_loss(lp, t, V, aggregation))


@pytest.mark.parametrize("old,new", [
    ("NllLossTorch_v1{M=16,V=12288,MEAN=0}", bind(L.NegativeLogLikelihood, rows=16, width=V, aggregation="sum")),
    ("NllLossTorch_v1{M=16,V=12288,MEAN=1}", bind(L.NegativeLogLikelihood, rows=16, width=V, aggregation="mean")),
], ids=str)
def test_lowering_is_the_replaced_definitions(old, new):
    got = LC.lower(new)
    assert (got.ands, got.type) == (_pin(old)["and"], _pin(old)["type"]), old


def test_the_launch_rule():
    assert L.launch((256, 49152), device="cuda") == bind(L.NegativeLogLikelihood, rows=256, width=49152, aggregation="mean")
    for shape, kw in (((8, V), {}), ((16, V), {"reduction": 0}), ((16, V), {"ignore_index": 3}), ((16, V), {"weighted": True})):
        with pytest.raises(ValueError):
            L.launch(shape, device="cuda", **kw)


@pytest.mark.parametrize("d,statics", [(L.NegativeLogLikelihood, {"rows": 15, "width": V, "aggregation": "mean"}),
                                       (L.NegativeLogLikelihood, {"rows": 16, "width": V, "aggregation": "none"})], ids=lambda a: getattr(a, "name", repr(a)))
def test_the_refusals(d, statics):
    with pytest.raises(ValueError):
        bind(d, **statics).signature()
