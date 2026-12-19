"""`RotaryEmbedding_v1{routine="aten"}` and `RotaryEmbeddingBackward_v1`: the references against the old gates, the gates
against the references, and the pins against the replaced Definitions'."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from op_circuits.registry import torch_attention as TA
from operations.position import rope as R
from operations.position import rope_backward as RB
from operations.position import rope_backward_reference as REF
from operations.position import rope_reference as FREF
from tests.library.circuits.test_layer_norm import _words

ROOT = Path(__file__).parents[3]
OLD = ROOT / "library/circuits/op_circuits/registry/torch_attention.circuit-check.json"


def test_references_are_the_old_gates():
    rng = np.random.default_rng(3)
    x, cs = _words(rng, 64, 8), _words(rng, 64, 8)
    got = FREF.rotary_embedding(x[:, None], cs, pairing="halves", routine="aten")[:, 0]
    assert np.array_equal(got, evaluate_words(bind(TA.RopeHf, D=8), x, cs))
    assert np.array_equal(REF.rotary_embedding_backward(x[:, None], cs)[:, 0], evaluate_words(bind(TA.RopeHfBackward, D=8), x, cs))


def test_gates_are_the_references():
    rng = np.random.default_rng(7)
    x, cs = _words(rng, 64, 2, 8), _words(rng, 64, 8)
    t = bind(R.RotaryEmbedding, heads=2, width=8, pairing="halves", routine="aten", norm=None)
    assert np.array_equal(evaluate_words(t, x, cs), FREF.rotary_embedding(x, cs, pairing="halves", routine="aten"))
    assert np.array_equal(evaluate_words(bind(RB.RotaryEmbeddingBackward, heads=2, width=8), x, cs),
                          REF.rotary_embedding_backward(x, cs))


@pytest.mark.parametrize("old,module,new", [
    ("RopeHf_v1{D=8}", "rope", "RotaryEmbeddingHeadBf16_v1{width=8}"),
    ("RopeHf_v1{D=16}", "rope", "RotaryEmbeddingHeadBf16_v1{width=16}"),
    ("RopeHfBackward_v1{D=8}", "rope_backward", "RotaryEmbeddingHeadBackward_v1{width=8}"),
    ("RopeHfBackward_v1{D=16}", "rope_backward", "RotaryEmbeddingHeadBackward_v1{width=16}"),
])
def test_pins_are_the_replaced_definitions(old, module, new):
    pins = json.loads((ROOT / f"library/circuits/operations/position/{module}.circuit-check.json").read_text())["definitions"]
    assert pins[new] == json.loads(OLD.read_text())["definitions"][old]


def test_launch():
    assert R.launch(routine="aten", heads=4, head_dim=64, rotary_dim=64, is_neox=True)["routine"] == "aten"
    with pytest.raises(ValueError):
        R.launch(routine="aten", heads=4, head_dim=64, rotary_dim=64, is_neox=False)
