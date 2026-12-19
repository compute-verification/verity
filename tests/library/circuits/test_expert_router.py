"""`ExpertRouter_v1`: its gates against its reference, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.moe import router as R
from operations.moe import router_reference as REF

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


CASES = [("softmax", "vllm", False), ("softmax", "vllm", True), ("sigmoid_bias", "vllm_block", True),
         ("sigmoid_bias", "vllm_warp", True), pytest.param("sigmoid_bias", "trtllm", True, marks=pytest.mark.slow)]


def _inputs(st):
    if st["score"] == "softmax":
        return (_bf16_logits(ROWS, st["experts"]),)
    return _f32_logits(ROWS, st["experts"]), _bias(st["experts"])


def _split(flat: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
    flat = np.asarray(flat).reshape(len(flat), -1)
    return flat[:, :topk], flat[:, topk:]


@pytest.mark.parametrize("score,routine,renormalize", CASES)
def test_gates_are_the_reference(score, routine, renormalize):
    st = _statics(score, routine, renormalize)
    ins = _inputs(st)
    args = ins if len(ins) == 1 else (ins[0], np.broadcast_to(ins[1], ins[0].shape))
    gw, gid = _split(evaluate_words(bind(R.ExpertRouter, **st), *args), st["k"])
    w, ids = REF.expert_router(*ins, **st)
    assert np.array_equal(gid.astype(np.int64), ids)
    assert np.array_equal(gw.astype(np.uint64), w.astype(np.uint64))


def test_launch_rule():
    assert R.router_launch("topk_softmax", 64, 5, 8, True) == dict(experts=64, k=8, score="softmax", renormalize=True,
                                                                   scale=None, routine="vllm", values_per_thread=8)
    assert R.router_launch("grouped_topk", 256, 1024, 8, True, 2.5)["routine"] == "vllm_block"
    assert R.router_launch("grouped_topk", 256, 1025, 8, True, 2.5)["routine"] == "vllm_warp"
    assert R.router_launch("trtllm_routing", 256, 7, 8, True, 2.5)["routine"] == "trtllm"
    with pytest.raises(ValueError):
        R.router_launch("grouped_topk", 256, 1, 8, False, 2.5)
