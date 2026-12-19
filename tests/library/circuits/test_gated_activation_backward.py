"""`GatedActivationBackward_v1`: the gates against the reference, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.activation import gated_backward as G
from operations.activation import gated_backward_reference as REF
from tests.library.circuits.test_layer_norm import _words



@pytest.mark.parametrize("contraction", G.CONTRACTIONS)
def test_gates_are_the_reference(contraction):
    rng = np.random.default_rng(8)
    g, x = _words(rng, 256, 2), _words(rng, 256, 2)
    t = bind(G.GatedActivationBackward, width=2, activation="silu", routine="cuda_expf", contraction=contraction)
    assert np.array_equal(evaluate_words(t, g, x), REF.silu_backward(g, x, contraction))


def test_launch():
    assert G.launch(width=512) == {"width": 512, "activation": "silu", "routine": "cuda_expf", "contraction": "fma"}
    with pytest.raises(ValueError):
        G.launch(width=512, activation="gelu_tanh", routine="cuda")
