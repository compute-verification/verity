"""`AllReduce_v1` and `AllGather_v1`: the reference against the word Definitions they replace, the gates against the reference,
the lowering against the replaced Boolean Definitions' pinned digests, and the launch rule against the old dispatch."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate

from operations.collective import all_reduce as A
from operations.collective import all_reduce_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
EDGES = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F80, 0xFF80, 0x7FC0, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80], np.uint16)
H200 = ((((((0, (1, 2)), 3), 5), 6), 4), 7)
BALANCED = (((0, 1), (2, 3)), ((4, 5), (6, 7)))
SHOT = {1: "one_shot", 2: "two_shot"}
TREES = (A.chain(tuple(range(8))),) * 4 + (BALANCED,) * 4


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _parts(n: int, world: int, N: int) -> np.ndarray:
    """n draws of WORLD x N bf16 words: near-cancelling magnitudes, subnormals and the edge words."""
    exp = RNG.integers(0, 3, size=(n, world, N)) + 126
    w = (RNG.integers(0, 2, size=(n, world, N)) << 15 | exp << 7 | RNG.integers(0, 128, size=(n, world, N))).astype(np.uint16)
    sub = RNG.random((n, world, N)) < 0.15
    w[sub] = (RNG.integers(0, 2, size=sub.sum()) << 15 | RNG.integers(0, 128, size=sub.sum())).astype(np.uint16)
    edge = RNG.random((n, world, N)) < 0.1
    w[edge] = RNG.choice(EDGES, size=edge.sum())
    return w


def _statics(world, width, reduction, order, flush_subnormals=False, shot=None, fusion=None):
    return dict(world=world, width=width, reduction=reduction, order=order, flush_subnormals=flush_subnormals, shot=shot,
                fusion=fusion)


def _cases():
    from op_circuits.registry import tp_allreduce as TA
    from op_circuits.registry import tp_allreduce_ring as TR
    from op_circuits.registry import tp_allreduce_trtllm as TT

    out = [(bind(TA.AllReduceMnnvl, WORLD=8, N=16, SHOT=s), A.launch("mnnvl", 8, 1 if s == 1 else 4096, 16, first=0, rows=1)) for s in (1, 2)]
    out += [(bind(TA.AllReduceNcclTree, WORLD=4, SIZE=16, CHAIN=(2, 0, 3, 1)), A.launch("nccl_tree", 4, 1, 16, node={"chain": (2, 0, 3, 1)}))]
    out += [(bind(TA.AllReduceCustom, WORLD=8, SIZE=64, STAGE=2), A.launch("custom", 8, 1, 64, node={"stage": 2}))]
    out += [(bind(TA.AllReduceMultimem, WORLD=8, SIZE=128, TREES=TREES, FTZ=f), A.launch("multimem", 8, 1, 128, node={"trees": TREES, "flush_subnormals": f}))
            for f in (False, True)]
    out += [(bind(TR.AllReduceNcclRing, WORLD=4, SIZE=64, RING=(1, 3, 0, 2), CHANNELS=2),
             A.launch("nccl_ring", 4, 1, 64, node={"ring": (1, 3, 0, 2), "channels": 2}))]
    out += [(bind(TT.AllReduceTrtllm, WORLD=8, N=16, SHOT=s, FP32ACC=acc),
             _statics(8, 16, "f32" if acc else "bf16", ((16, A.chain(tuple(range(8)))),), True, SHOT[s])) for s in (1, 2) for acc in (False, True)]
    return out


@pytest.mark.parametrize("old,statics", _cases(), ids=lambda x: getattr(x, "id", None) and x.id.split("{")[0])
def test_reference_is_the_replaced_word_definitions(old, statics):
    parts = _parts(6, statics["world"], statics["width"])
    for p in parts:
        want = np.array(evaluate(old, [int(x) for x in p.reshape(-1)]), np.uint16)
        assert np.array_equal(R.all_reduce(p, statics["reduction"], statics["order"], statics["flush_subnormals"], statics["shot"]), want)


def test_reference_is_the_served_chain_but_for_nan():
    """The served chain's old Definition rounds a NaN to aten's 0x7FC0; NCCL's ``__hadd2`` gives 0x7FFF."""
    from op_circuits.registry import b1_tp2

    for p in _parts(8, 4, 16):
        want = np.array(evaluate(bind(b1_tp2.AllReduce, WORLD=4, N=16), [int(x) for x in p.reshape(-1)]), np.uint16)
        got = R.all_reduce(p, "bf16", ((16, A.nested((0, 1, 2, 3))),))
        assert np.array_equal(np.where(want == 0x7FC0, np.uint16(0x7FFF), want), got)


@pytest.mark.parametrize("shot", (1, 2))
def test_fused_reference_is_the_replaced_word_definitions(shot):
    from op_circuits.registry import tp_allreduce as TA

    parts, res, w = _parts(1, 2, 256)[0], _parts(1, 1, 256)[0, 0], _parts(1, 1, 256)[0, 0]
    old = bind(TA.AllReduceRmsNormMnnvl, WORLD=2, N=256, SHOT=shot, CLUSTER=1, EPS=1e-5, FMA=shot == 2)
    want = np.array(evaluate(old, [int(x) for x in parts.reshape(-1)], [int(x) for x in res], [int(x) for x in w]), np.uint16)
    a = R.all_reduce(parts, "lamport", ((256, (0, 1)),), True, SHOT[shot])
    r = R.residual(a, res, "lamport")
    assert np.array_equal(np.concatenate([R.rmsnorm(r, w, "lamport", SHOT[shot], 1, 1e-5, shot == 2), r]), want)


def test_fused_trtllm_reference_is_the_replaced_word_definition():
    from op_circuits.registry import tp_allreduce_trtllm as TT

    parts, res, w = _parts(1, 8, 512)[0], _parts(1, 1, 512)[0, 0], _parts(1, 1, 512)[0, 0]
    old = bind(TT.AllReduceRmsNormTrtllm, WORLD=8, N=512, SHOT=2, CLUSTER=2, EPS=1e-5, FMA=True)
    want = np.array(evaluate(old, [int(x) for x in parts.reshape(-1)], [int(x) for x in res], [int(x) for x in w]), np.uint16)
    r = R.residual(R.all_reduce(parts, "f32", ((512, A.chain(tuple(range(8)))),), True, "two_shot"), res, "f32")
    assert np.array_equal(np.concatenate([R.rmsnorm(r, w, "f32", "two_shot", 2, 1e-5, True), r]), want)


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
    want = np.stack([R.all_reduce(p, statics["reduction"], statics["order"], statics["flush_subnormals"], statics["shot"]) for p in parts])
    assert np.array_equal(got, want)


def test_gather_gates_are_the_reference():
    parts, tail = _parts(4, 3, 8), _parts(4, 5, 2)
    got = evaluate_words(bind(A.AllGather, world=3, width=8, tail=(5, 2)), parts, tail)
    assert np.array_equal(got, np.stack([R.all_gather(p, t) for p, t in zip(parts, tail)]))


@pytest.mark.parametrize("module,key,target", [
    ("boolean_tp_allreduce", "AllReduceNcclTreeCoordinate_v2{WORLD=8,CHAIN=(0,1,2,3,4,5,6,7)}",
     lambda: bind(A.AllReduceElement, world=8, reduction="bf16", tree=A.nested(tuple(range(8))), flush_subnormals=False, shot=None)),
    ("boolean_tp_allreduce", "AllReduceNcclTree_v2{WORLD=4,SIZE=8,CHAIN=(2,0,3,1)}",
     lambda: bind(A.AllReduce, **A.launch("nccl_tree", 4, 1, 8, node={"chain": (2, 0, 3, 1)}))),
    ("boolean_tp_combine", "AllReduceResidualMnnvlCoordinate_v2{WORLD=8,SHOT=2}",
     lambda: bind(A.AllReduce, **_statics(8, 1, "lamport", ((1, A.chain(tuple(range(8)))),), True, "two_shot", "residual"))),
    ("boolean_sigma", "AllReduceResidualMnnvl_v2{WORLD=2,N=2,SHOT=1}",
     lambda: bind(A.AllReduce, **_statics(2, 2, "lamport", ((2, (0, 1)),), True, "one_shot", "residual"))),
    ("boolean_sigma", "AllGather_v2{WORLD=2,N=2}", lambda: bind(A.AllGather, world=2, width=2, tail=None)),
])
def test_lowering_is_the_replaced_definitions(module, key, target):
    got = L.lower(target())
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch_is_the_old_dispatch():
    from op_circuits.registry import tp_allreduce as TA
    from op_circuits.registry import tp_allreduce_ring as TR
    from op_circuits.registry import tp_allreduce_trtllm as TT

    for M in (1, 10, 11, 42, 300):
        assert A.launch("mnnvl", 8, M, 6144, rows=1)["shot"] == SHOT[TA.mnnvl_shot(M, 6144, 8)]
        assert A.mnnvl_cluster(M, 6144, 132) == TA.mnnvl_grid(M, 6144, 132)[1]
        for fused in (False, True):
            assert A.launch("trtllm", 8, M, 6144, rows=1, fused="residual" if fused else None)["shot"] == SHOT[TT.trtllm_shot(M, 6144, 8, fused=fused)]
    size = 3 * 16384
    order = A.launch("nccl_ring", 8, 3, 16384, node={"ring": tuple(range(8)), "channels": 4})["order"]
    old = TR.nccl_ring_runs(8, size, 4)
    assert sum(n for n, _ in order) == size and len(order) <= len(old)
    at = 0
    for n, t in order:
        assert all(A.nested(TR.nccl_ring_chain(tuple(range(8)), c)) == t for lo, hi, c in old if at <= lo < at + n)
        at += n
    for stage in (1, 2):
        got = A.launch("custom", 8, 4, 16, first=1, rows=1, node={"stage": stage})["order"]
        want = [(min(hi, 32) - max(lo, 16), A.chain(TA.custom_order(8, s))) for lo, hi, s in TA.custom_owners(8, 64, stage) if lo < 32 and hi > 16]
        assert list(got) == want
    assert A.custom_stage(8, 300 * 1024) == 2 and A.custom_stage(4, 300 * 1024) == 1


@pytest.mark.parametrize("reduction,shot", [("lamport", "one_shot"), ("lamport", "two_shot"), ("f32", "two_shot")])
def test_residual_gates_are_the_reference(reduction, shot):
    parts, res = _parts(32, 8, 8), _parts(32, 1, 8)[:, 0]
    order = ((8, A.chain(tuple(range(8)))),)
    got = evaluate_words(bind(A.AllReduce, **_statics(8, 8, reduction, order, True, shot, "residual")), parts, res)
    want = np.stack([R.residual(R.all_reduce(p, reduction, order, True, shot), r, reduction) for p, r in zip(parts, res)])
    assert np.array_equal(got, want)
