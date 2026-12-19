"""`ExpertCombine_v1` and `SharedExpertCombine_v1`: the reference against the word Definitions they replace, the gates against the
reference, the lowerings against the replaced Boolean Definitions' pins, and the launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.evaluation.bits import evaluate_words

from operations.moe import combine as CB
from operations.moe import combine_reference as REF
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(5)
EDGES = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80], np.uint16)


def _words(*shape: int) -> np.ndarray:
    w = RNG.normal(0, 3, size=shape).astype(np.float32).view(np.uint32) >> 16
    w = w.astype(np.uint16).reshape(-1)
    w[:len(EDGES)] = EDGES
    w[len(EDGES):2 * len(EDGES)] = RNG.integers(0, 1 << 16, size=len(EDGES), dtype=np.uint16)
    return w.reshape(shape)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def test_vllm_reference_is_the_replaced_word_definition():
    from op_circuits.registry import moe as M

    parts = _words(64, 8, 4)
    old = evaluate_batch(bind(M.MoeSum, TOPK=8, H=4), parts, kernel="reference")
    assert np.array_equal(REF.expert_combine(parts, routine="vllm"), np.asarray(old).reshape(64, 4))


def test_trtllm_reference_is_the_replaced_word_definition():
    from op_circuits.registry import trtllm_moe as TM

    w, parts = _words(64, 8), _words(64, 8, 1)
    old = evaluate_batch(bind(TM.MoeSumCoordinateWTrtllm, K=8), w, parts[..., 0], kernel="reference")
    assert np.array_equal(REF.expert_combine(parts, w, routine="trtllm")[:, 0], np.asarray(old).reshape(64))


def test_shared_reference_is_the_replaced_definition():
    from op_circuits.registry import mla

    r, s = _words(64, 4), _words(64, 4)[::-1].copy()
    old = evaluate_words(bind(mla.MoeSharedCombine, H=4, RSF=0x3FE66666), r, s)
    assert np.array_equal(REF.shared_expert_combine(r, s, scale=1.8), np.asarray(old).reshape(64, 4))


@pytest.mark.parametrize("routine", CB.ROUTINES)
def test_gates_are_the_reference(routine):
    parts, w = _words(64, 4, 8), _words(64, 4)
    t = bind(CB.ExpertCombine, k=4, width=8, routine=routine)
    got = evaluate_words(t, w, parts) if routine == "trtllm" else evaluate_words(t, parts)
    assert np.array_equal(np.asarray(got).reshape(64, 8), REF.expert_combine(parts, w, routine=routine))


def test_shared_gates_are_the_reference():
    r, s = _words(64, 8), _words(64, 8)[::-1].copy()
    got = evaluate_words(bind(CB.SharedExpertCombine, width=8, scale=1.8), r, s)
    assert np.array_equal(np.asarray(got).reshape(64, 8), REF.shared_expert_combine(r, s, scale=1.8))


@pytest.mark.parametrize("module,key,new", [
    ("boolean_moe", "MoeSumCoordinate_v2{TOPK=8}", bind(CB.ExpertCombineElement, k=8, routine="vllm")),
    ("mla", "MoeSharedCombine_v1{H=8,RSF=1072064102}", bind(CB.SharedExpertCombine, width=8, scale=1.8)),
])
def test_lowering_is_the_replaced_definitions(module, key, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"])


def test_launch_rule():
    assert CB.combine_launch("moe_sum", 8, 6144) == dict(k=8, width=6144, routine="vllm")
    assert CB.combine_launch("trtllm_finalize", 8, 6144)["routine"] == "trtllm"
