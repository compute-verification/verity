"""`operations.optimizer.sgd`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.optimizer import sgd as S
from operations.optimizer.adamw import CONTRACTIONS
from operations.optimizer import sgd_reference as R
from tests.library.circuits.test_adamw import _f64, _words

U32 = np.uint32


@pytest.mark.parametrize("contraction", CONTRACTIONS)
def test_sgd_gates_are_the_reference(contraction):
    rng = np.random.default_rng(7)
    p, g = _words(rng, 800, 0.04).reshape(200, 4), _words(rng, 800, 1e-3).reshape(200, 4)
    alpha = np.where(rng.random(200) < 0.7, np.float32(-1e-2).view(U32), _words(rng, 200)).astype(U32)[:, None]
    want = R.sgd_step(contraction, p, g, alpha)
    got = evaluate_words(bind(S.SgdStep, width=4, contraction=contraction), p, g, alpha)
    assert np.array_equal(np.asarray(got).reshape(want.shape), want)


def test_scalar_is_the_reference():
    lrs = _f64([1e-2, 0.0, -0.0, -1.0, 1e300, float("nan")])
    got = np.asarray(evaluate_words(bind(S.SgdStepScalar), lrs)).reshape(-1, 2)
    assert [(int(w), bool(ok)) if ok else (None, False) for w, ok in got] == [
        (w, ok) if ok else (None, False) for w, ok in map(R.sgd_step_scalar, map(int, lrs))]


def test_launch_rule():
    assert S.launch((64,), dtype="float32") == [(S.SgdStepScalar, {}), (S.SgdStep, dict(width=64, contraction="fma"))]
    for bad in (dict(momentum=0.9), dict(fused=True), dict(dtype="bfloat16")):
        with pytest.raises(ValueError):
            S.launch((64,), **{"dtype": "float32", **bad})
