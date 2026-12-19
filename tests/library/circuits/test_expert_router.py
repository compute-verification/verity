"""`ExpertRouter_v1`: its reference against the word Definitions it replaces, its gates against its reference, its inner Calls'
lowerings against the replaced Boolean Definitions' pins, and its launch rule."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.evaluation.bits import evaluate_words

from operations.moe import router as R
from operations.moe import router_reference as REF
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
ROWS = 24
F32_EDGES = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x00000001, 0x80000001, 0x41900000,
                      0xC1900000, 0x3F800000, 0xBF800000], np.uint32)


def _bf16_logits(n: int, e: int) -> np.ndarray:
    x = (RNG.normal(0, 2, size=(n, e)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    x[0, :] = x[0, 0]
    x[1, 0], x[2, 1], x[3, :2] = 0x7FC0, 0xFF80, 0x8000
    return x


def _f32_logits(n: int, e: int) -> np.ndarray:
    x = RNG.normal(0, 4, size=(n, e)).astype(np.float32).view(np.uint32).copy()
    x[0, :] = x[0, 0]
    x[1, :len(F32_EDGES[:e])] = F32_EDGES[:e]
    x[2, :] = 0xFF800000
    return x


def _bias(e: int) -> np.ndarray:
    return (RNG.normal(0, 0.1, size=e).astype(np.float32)).view(np.uint32)


def _statics(score, routine, renormalize=True):
    if score == "softmax":
        return dict(experts=8, k=2, score=score, renormalize=renormalize, scale=None, routine=routine, values_per_thread=4)
    return dict(experts=8, k=2, score=score, renormalize=True, scale=2.5, routine=routine, values_per_thread=None)


def _old(st):
    from op_circuits.registry import moe as M
    from op_circuits.registry import trtllm_moe as TM

    if st["score"] == "softmax":
        d = M.MoeRouterTopKOrderedNorm if st["renormalize"] else M.MoeRouterTopKOrdered
        return bind(d, E=st["experts"], TOPK=st["k"], VPT=st["values_per_thread"])
    if st["routine"] == "trtllm":
        return bind(TM.MoeRouterSigmoidBiasTrtllm, E=st["experts"], TOPK=st["k"], SCALE=st["scale"])
    kernel = {"vllm_block": "block", "vllm_warp": "warp"}[st["routine"]]
    return bind(M.MoeRouterSigmoidBias, E=st["experts"], TOPK=st["k"], SCALE=st["scale"], KERNEL=kernel)


CASES = [("softmax", "vllm", False), ("softmax", "vllm", True), ("sigmoid_bias", "vllm_block", True),
         ("sigmoid_bias", "vllm_warp", True), ("sigmoid_bias", "trtllm", True)]


def _inputs(st):
    if st["score"] == "softmax":
        return (_bf16_logits(ROWS, st["experts"]),)
    return _f32_logits(ROWS, st["experts"]), _bias(st["experts"])


def _split(flat: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(flat).reshape(len(flat), -1)
    return flat[:, :topk], flat[:, topk:]


@pytest.mark.parametrize("score,routine,renormalize", CASES)
def test_reference_is_the_replaced_word_definitions(score, routine, renormalize):
    """The TRT-LLM routing's word form is slow to evaluate (its MUFU.TANH per expert), so it reads four rows, the edges among them."""
    st = _statics(score, routine, renormalize)
    ins = _inputs(st)
    if routine == "trtllm":
        ins = (ins[0][:4], ins[1])
    w, ids = REF.expert_router(*ins, **st)
    args = ins if len(ins) == 1 else (ins[0], np.broadcast_to(ins[1], ins[0].shape))
    ow, oid = _split(evaluate_batch(_old(st), *args, kernel="reference"), st["k"])
    assert np.array_equal(ids, oid.astype(np.int64))
    assert np.array_equal(w.astype(np.uint64), ow.astype(np.uint64))


@pytest.mark.parametrize("score,routine,renormalize", CASES)
def test_gates_are_the_reference(score, routine, renormalize):
    st = _statics(score, routine, renormalize)
    ins = _inputs(st)
    args = ins if len(ins) == 1 else (ins[0], np.broadcast_to(ins[1], ins[0].shape))
    gw, gid = _split(evaluate_words(bind(R.ExpertRouter, **st), *args), st["k"])
    w, ids = REF.expert_router(*ins, **st)
    assert np.array_equal(gid.astype(np.int64), ids)
    assert np.array_equal(gw.astype(np.uint64), w.astype(np.uint64))


def _pin(key: str) -> dict:
    return json.loads((OLD / "boolean_moe.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.parametrize("key,new", [
    ("MoeRouterShift_v1{E=8,VPT=4}", bind(R.ExpertRouterRowShift, experts=8, values_per_thread=4)),
    ("MoeRouterSelect_v1{E=8,TOPK=2}", bind(R.ExpertRouterRowSelect, experts=8, k=2, score="softmax", scale=None, routine="vllm")),
    ("MoeRouterBiasTopK_v1{E=8,TOPK=2,SCALE=2.5,KERNEL='warp'}",
     bind(R.ExpertRouterRowSelect, experts=8, k=2, score="sigmoid_bias", scale=2.5, routine="vllm_warp")),
    ("MoeRouterSigmoidOut_v1", bind(R.ExpertRouterElementOut, routine="cuda_tanhf")),
])
def test_lowering_is_the_replaced_definitions(key, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(key)["and"], _pin(key)["type"])


def test_launch_rule():
    assert R.router_launch("topk_softmax", 64, 5, 8, True) == dict(experts=64, k=8, score="softmax", renormalize=True,
                                                                   scale=None, routine="vllm", values_per_thread=8)
    assert R.router_launch("grouped_topk", 256, 1024, 8, True, 2.5)["routine"] == "vllm_block"
    assert R.router_launch("grouped_topk", 256, 1025, 8, True, 2.5)["routine"] == "vllm_warp"
    assert R.router_launch("trtllm_routing", 256, 7, 8, True, 2.5)["routine"] == "trtllm"
    with pytest.raises(ValueError):
        R.router_launch("grouped_topk", 256, 1, 8, False, 2.5)
