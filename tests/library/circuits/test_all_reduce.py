"""`AllReduce_v1` and `AllGather_v1`: the gates against the reference, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.collective import all_reduce as A
from operations.collective import all_reduce_reference as R

RNG = np.random.default_rng(11)
EDGES = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F80, 0xFF80, 0x7FC0, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80], np.uint16)
H200 = ((((((0, (1, 2)), 3), 5), 6), 4), 7)
BALANCED = (((0, 1), (2, 3)), ((4, 5), (6, 7)))


def _parts(n: int, world: int, N: int) -> np.ndarray:
    """n draws of WORLD x N bf16 words: near-cancelling magnitudes, subnormals and the edge words."""
    exp = RNG.integers(0, 3, size=(n, world, N)) + 126
    w = (RNG.integers(0, 2, size=(n, world, N)) << 15 | exp << 7 | RNG.integers(0, 128, size=(n, world, N))).astype(np.uint16)
    sub = RNG.random((n, world, N)) < 0.15
    w[sub] = (RNG.integers(0, 2, size=sub.sum()) << 15 | RNG.integers(0, 128, size=sub.sum())).astype(np.uint16)
    edge = RNG.random((n, world, N)) < 0.1
    w[edge] = RNG.choice(EDGES, size=edge.sum())
    return w


def _statics(world, width, reduction, order, flush_to_zero=False, shot=None, fusion=None):
    return dict(world=world, width=width, reduction=reduction, order=order, flush_to_zero=flush_to_zero, shot=shot,
                fusion=fusion)


@pytest.mark.parametrize("statics", [
    _statics(8, 8, "lamport", ((8, A.chain(tuple(range(8)))),), True, "two_shot"),
    _statics(4, 8, "bf16", ((8, A.nested((2, 0, 3, 1))),)),
    _statics(8, 8, "f32", ((8, H200),), False),
    _statics(8, 8, "f32", ((8, BALANCED),), True),
    _statics(8, 8, "bf16", ((8, A.chain(tuple(range(8)))),), True, "one_shot"),
    _statics(8, 16, "f32", ((8, A.chain((3, 4, 5, 6, 7, 0, 1, 2))), (8, A.chain(tuple(range(8))))), True, "two_shot"),
], ids=["lamport", "nccl", "multimem", "multimem_ftz", "trtllm", "runs"])
def test_gates_are_the_reference(statics):
    parts = _parts(64, statics["world"], statics["width"])
    got = evaluate_words(bind(A.AllReduce, **statics), parts)
    want = np.stack([R.all_reduce(p, statics["reduction"], statics["order"], statics["flush_to_zero"], statics["shot"]) for p in parts])
    assert np.array_equal(got, want)


def test_gather_gates_are_the_reference():
    parts, tail = _parts(4, 3, 8), _parts(4, 5, 2)
    got = evaluate_words(bind(A.AllGather, world=3, width=8, tail=(5, 2)), parts, tail)
    assert np.array_equal(got, np.stack([R.all_gather(p, t) for p, t in zip(parts, tail)]))


@pytest.mark.parametrize("reduction,shot", [("lamport", "one_shot"), ("lamport", "two_shot"), ("f32", "two_shot")])
def test_residual_gates_are_the_reference(reduction, shot):
    parts, res = _parts(32, 8, 8), _parts(32, 1, 8)[:, 0]
    order = ((8, A.chain(tuple(range(8)))),)
    got = evaluate_words(bind(A.AllReduce, **_statics(8, 8, reduction, order, True, shot, "residual")), parts, res)
    want = np.stack([R.residual(R.all_reduce(p, reduction, order, True, shot), r, reduction) for p, r in zip(parts, res)])
    assert np.array_equal(got, want)


def test_launch():
    ranks = tuple(range(8))
    shots = {m: A.launch("mnnvl", 8, m, 6144, rows=1)["shot"] for m in (1, 10, 11, 42, 300)}
    assert shots == {1: "one_shot", 10: "one_shot", 11: "two_shot", 42: "two_shot", 300: "two_shot"}
    assert [A.mnnvl_cluster(m, 6144, 132) for m in (1, 10, 11, 42, 300)] == [8, 8, 8, 2, 1]
    for fused in (None, "residual"):
        assert [A.launch("trtllm", 8, m, 6144, rows=1, fused=fused)["shot"] for m in (42, 300)] == ["one_shot", "two_shot"]
    order = A.launch("nccl_ring", 8, 3, 16384, node={"ring": ranks, "channels": 4})["order"]
    assert len(order) == 24 and sum(n for n, _ in order) == 3 * 16384
    assert order[:2] == ((2048, A.nested((0, 7, 6, 5, 4, 3, 2, 1))), (2048, A.nested((1, 0, 7, 6, 5, 4, 3, 2))))
    assert A.launch("custom", 8, 4, 16, first=1, rows=1, node={"stage": 1})["order"] == ((16, A.chain(ranks)),)
    assert A.launch("custom", 8, 4, 16, first=1, rows=1, node={"stage": 2})["order"] == (
        (8, A.chain((2, 3, 4, 5, 6, 7, 0, 1))), (8, A.chain((3, 4, 5, 6, 7, 0, 1, 2))))
    assert A.custom_stage(8, 300 * 1024) == 2 and A.custom_stage(4, 300 * 1024) == 1


@pytest.mark.parametrize("reduction,world,width,shot,cluster,fma", [("lamport", 2, 256, "one_shot", 1, False),
                                                                   ("lamport", 2, 256, "two_shot", 1, True),
                                                                   ("f32", 8, 512, "two_shot", 2, True)])
def test_fused_norm_gates_are_the_reference(reduction, world, width, shot, cluster, fma):
    parts, res, w = _parts(2, world, width), _parts(2, 1, width)[:, 0], _parts(2, 1, width)[:, 0]
    order = ((width, A.chain(tuple(range(world)))),)
    got = evaluate_words(bind(A.AllReduce, **_statics(world, width, reduction, order, True, shot, ("rms_norm", cluster, 1e-5, fma))), parts, res, w)
    for i in range(len(parts)):
        r = R.residual(R.all_reduce(parts[i], reduction, order, True, shot), res[i], reduction)
        assert np.array_equal(np.asarray(got[i]).reshape(-1), np.concatenate([R.rmsnorm(r, w[i], reduction, shot, cluster, 1e-5, fma), r]))
