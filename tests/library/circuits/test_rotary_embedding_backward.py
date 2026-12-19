"""`RotaryEmbedding_v1{routine="aten"}` and `RotaryEmbeddingBackward_v1`: the gates against the references, and the launch
rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.position import rope as R
from operations.position import rope_backward as RB
from operations.position import rope_backward_reference as REF
from operations.position import rope_reference as FREF
from tests.library.circuits.test_layer_norm import _words


def test_gates_are_the_references():
    rng = np.random.default_rng(7)
    x, cs = _words(rng, 64, 2, 8), _words(rng, 64, 8)
    t = bind(R.RotaryEmbedding, heads=2, width=8, pairing="halves", routine="aten", norm=None)
    assert np.array_equal(evaluate_words(t, x, cs), FREF.rotary_embedding(x, cs, pairing="halves", routine="aten"))
    assert np.array_equal(evaluate_words(bind(RB.RotaryEmbeddingBackward, heads=2, width=8), x, cs),
                          REF.rotary_embedding_backward(x, cs))


def test_launch():
    assert R.launch(routine="aten", heads=4, head_dim=64, rotary_dim=64, is_neox=True)["routine"] == "aten"
    with pytest.raises(ValueError):
        R.launch(routine="aten", heads=4, head_dim=64, rotary_dim=64, is_neox=False)
