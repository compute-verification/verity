"""`GatedActivationBackward_v1`: SiLU's forward (`GatedActivation_v1`) and gradient references against the old numpy
models, the gates against the reference, the pins against the replaced Definitions', and the launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.activation import gated_backward as G
from operations.activation import gated_backward_reference as REF
from operations.activation import gated_reference
from tests.library.circuits import torch_step as NS
from tests.library.circuits.test_layer_norm import _words

ROOT = Path(__file__).parents[3]
OLD = ROOT / "library/circuits/op_circuits/registry/torch_train.circuit-check.json"
NEW = ROOT / "library/circuits/operations/activation/gated_backward.circuit-check.json"


def test_references_are_the_old_models():
    """SiLU's forward is the old model on every bf16 word; its gradient on random words under each contraction."""
    x = np.arange(1 << 16, dtype=np.uint16)
    assert np.array_equal(gated_reference.gated_activation("silu", "cuda_expf", x), NS.silu(x))
    rng = np.random.default_rng(2)
    g, x = _words(rng, 4096), x[rng.permutation(1 << 16)[:4096]]
    for contraction in G.CONTRACTIONS:
        assert np.array_equal(REF.silu_backward(g, x, contraction), NS.silu_backward(g, x, contraction == "fma"))


@pytest.mark.parametrize("contraction", G.CONTRACTIONS)
def test_gates_are_the_reference(contraction):
    rng = np.random.default_rng(8)
    g, x = _words(rng, 256, 2), _words(rng, 256, 2)
    t = bind(G.GatedActivationBackward, width=2, activation="silu", routine="cuda_expf", contraction=contraction)
    assert np.array_equal(evaluate_words(t, g, x), REF.silu_backward(g, x, contraction))


@pytest.mark.parametrize("old,new", [
    ("SiluTorchIn_v1{N=8}", "GatedActivationBackwardReduction_v1{width=8}"),
    ("SiluTorchIn_v1{N=2}", "GatedActivationBackwardReduction_v1{width=2}"),
    ("SiluTorchBackwardOut_v1{N=2,CONTRACT=0}", "GatedActivationBackwardOutput_v1{width=2,contraction='mul_add'}"),
    ("SiluTorchBackwardOut_v1{N=2,CONTRACT=1}", "GatedActivationBackwardOutput_v1{width=2,contraction='fma'}"),
    ("SiluTorchBackward_v1{N=2,EX2=MufuEx2Ftz_v2,CONTRACT=0}",
     "GatedActivationBackward_v1{width=2,activation='silu',routine='cuda_expf',contraction='mul_add'}"),
    ("SiluTorchBackward_v1{N=2,EX2=MufuEx2Ftz_v2,CONTRACT=1}",
     "GatedActivationBackward_v1{width=2,activation='silu',routine='cuda_expf',contraction='fma'}"),
])
def test_pins_are_the_replaced_definitions(old, new):
    assert json.loads(NEW.read_text())["definitions"][new] == json.loads(OLD.read_text())["definitions"][old]


def test_launch():
    assert G.launch(width=512) == {"width": 512, "activation": "silu", "routine": "cuda_expf", "contraction": "fma"}
    with pytest.raises(ValueError):
        G.launch(width=512, activation="gelu_tanh", routine="cuda")
