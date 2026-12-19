"""`operations.optimizer.sgd`: its gates against its reference and the replaced Definition, its lowering against the replaced
pins, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.registry import torch_optim as TO
from operations.optimizer import sgd as S
from operations.optimizer.adamw import CONTRACTIONS
from operations.optimizer import sgd_reference as R
from tests.library.circuits import lowering_compare as L
from tests.library.circuits.test_adamw import FLAGS, _f64, _words

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
U32 = np.uint32


@pytest.mark.parametrize("contraction", CONTRACTIONS)
def test_sgd_gates_are_the_reference_and_the_replaced_definition(contraction):
    rng = np.random.default_rng(7)
    p, g = _words(rng, 800, 0.04).reshape(200, 4), _words(rng, 800, 1e-3).reshape(200, 4)
    alpha = np.where(rng.random(200) < 0.7, np.float32(-1e-2).view(U32), _words(rng, 200)).astype(U32)[:, None]
    want = R.sgd_step(contraction, p, g, alpha)
    got = evaluate_words(bind(S.SgdStep, width=4, contraction=contraction), p, g, alpha)
    old = evaluate_words(bind(TO.SgdForeach, N=4, ALPHA_FMA=FLAGS[contraction]), p, g, alpha)
    assert np.array_equal(np.asarray(got).reshape(want.shape), want)
    assert np.array_equal(np.asarray(old).reshape(want.shape), want)


def test_scalar_is_the_reference():
    lrs = _f64([1e-2, 0.0, -0.0, -1.0, 1e300, float("nan")])
    got = np.asarray(evaluate_words(bind(S.SgdStepScalar), lrs)).reshape(-1, 2)
    assert [(int(w), bool(ok)) if ok else (None, False) for w, ok in got] == [
        (w, ok) if ok else (None, False) for w, ok in map(R.sgd_step_scalar, map(int, lrs))]


@pytest.mark.parametrize("key,new", [
    ("SgdForeach_v1{N=4,ALPHA_FMA=1}", bind(S.SgdStep, width=4, contraction="fma")),
    ("TorchSgdScalar_v1", S.SgdStepScalar),
])
def test_lowering_is_the_replaced_definitions(key, new):
    pin = json.loads((OLD / "torch_optim.circuit-check.json").read_text())["definitions"][key]
    got = L.lower(new)
    assert (got.ands, got.type) == (pin["and"], pin["type"]), key


def test_launch_rule():
    assert S.launch((64,), dtype="float32") == [(S.SgdStepScalar, {}), (S.SgdStep, dict(width=64, contraction="fma"))]
    for bad in (dict(momentum=0.9), dict(fused=True), dict(dtype="bfloat16")):
        with pytest.raises(ValueError):
            S.launch((64,), **{"dtype": "float32", **bad})
