"""`operations.training.attention`: its reference against the captured kernels' words and the word Definitions it replaces, its
gates against its reference, the eager forward and backward against the replaced blocks with RoPE outside, its lowering
against the replaced Definitions', and its launch rule."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate

from operations.training import attention as A
from operations.training import attention_reference as R
from tests.library.circuits import lowering_compare as L

FIXTURES = Path(__file__).parent / "fixtures"
RNG = np.random.default_rng(11)
FLASH = {"routine": "flash_attention_2", "heads": 1, "kv_heads": 1}


def _bf16(*shape: int, scale: float = 1.0) -> np.ndarray:
    return ((RNG.standard_normal(shape) * scale).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _f32(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape).astype(np.float32).view(np.uint32).astype(np.uint64)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_forward_reference_is_the_captured_kernels_words():
    d = np.load(FIXTURES / "fa2_train_sm120.npz")
    for case in sorted({k.rsplit("/", 1)[0] for k in d.files}):
        tile, split = (256, True) if case.startswith("s/") else (128, False)
        k, v = d[f"{case}/k"].tolist(), d[f"{case}/v"].tolist()
        for i, r in enumerate(d[f"{case}/rows"].tolist()):
            n = (r // tile + 1) * tile
            pad = [[0] * len(k[0])] * max(0, n - len(k))
            o, lse = R.row(d[f"{case}/q"][i].tolist(), (k + pad)[:n], (v + pad)[:n], r, tile, split)
            assert (o, lse) == (_ints(d[f"{case}/o"][i]), int(d[f"{case}/lse"][i])), (case, r)


def test_the_backward_reference_is_the_captured_kernels_dq():
    d = np.load(FIXTURES / "fa2_train_bwd_sm120.npz")
    tile = 128
    for case in sorted({k.rsplit("/", 1)[0] for k in d.files if k.startswith("rows/")}):
        k, v = d[f"{case}/k"].tolist(), d[f"{case}/v"].tolist()
        for i, r in enumerate(d[f"{case}/rows"].tolist()):
            q, do = d[f"{case}/q"][i].tolist(), d[f"{case}/do"][i].tolist()
            pre = R.row_sum(do, d[f"{case}/o"][i].tolist(), int(d[f"{case}/lse"][i]))
            parts = [R.backward_row(q, k[b * tile:(b + 1) * tile], v[b * tile:(b + 1) * tile], do, *pre,
                                    min(tile, r - b * tile + 1))[2] for b in range(r // tile + 1)]
            assert R.query_end(parts, int(d[f"{case}/ns"])) == _ints(d[f"{case}/dq"][i]), (case, r)


@pytest.mark.parametrize("split", [False, True])
def test_the_forward_reference_is_the_replaced_words(split):
    from op_circuits.registry import fa2_train as OLD

    D, BN = 16, 16
    q, k, v = _bf16(D), _bf16(2 * BN, D, scale=3.0), _bf16(2 * BN, D)
    old = bind(OLD.Fa2TrainSplitRow, D=D, BN=BN, NS=2, NVIS=5) if split else bind(OLD.Fa2TrainRow, D=D, BN=BN, NB=2, NVIS=5)
    o, lse = R.row(q.tolist(), k.tolist(), v.tolist(), BN + 4, BN, split)
    assert _ints(evaluate(old, _ints(q), _ints(k), _ints(v))) == o + [lse]


def test_the_backward_reference_is_the_replaced_words():
    from op_circuits.registry import fa2_train_bwd as OLD

    T, D, BM, BN, NS = 32, 32, 16, 16, 2
    q, k, v, do = (_bf16(T, D) for _ in range(4))
    o, lse = R.flash_attention(q.tolist(), k.tolist(), v.tolist(), BN)
    want = R.flash_attention_backward(do.tolist(), q.tolist(), k.tolist(), v.tolist(), o.tolist(), lse.tolist(), BM, BN, NS)
    got = evaluate(bind(OLD.Fa2TrainBwdHead, T=T, D=D, BM=BM, BN=BN, NS=NS), *(_ints(a) for a in (do, q, k, v, o, lse)))
    assert _ints(got) == _ints(np.concatenate([a.ravel() for a in want]))


@pytest.mark.parametrize("split", [None, (4, 1)])
def test_the_forward_gates_are_the_reference(split):
    D, BN, n = 16, 16, 2
    q, k, v = _bf16(n, D), _bf16(n, BN, D, scale=3.0), _bf16(n, BN, D)
    got = evaluate_words(bind(A.CausalAttentionRow, width=D, tile=BN, tiles=1, visible=5, split=split), q, k.reshape(n, -1),
                         v.reshape(n, -1))
    for i in range(n):
        o, lse = R.row(q[i].tolist(), k[i].tolist(), v[i].tolist(), 4, BN, split is not None)
        assert _ints(got[i]) == o + [lse]


def test_the_backward_gates_are_the_reference():
    T, D = 16, 32
    q, k, v, do = (_bf16(T, D) for _ in range(4))
    o, lse = R.flash_attention(q.tolist(), k.tolist(), v.tolist(), 16)
    want = R.flash_attention_backward(do.tolist(), q.tolist(), k.tolist(), v.tolist(), o.tolist(), lse.tolist(), 16, 16, 1)
    t = bind(A.CausalAttentionBackward, **FLASH, keys=T, width=D, query_tile=16, tile=16, buffers=1)
    got = evaluate_words(t, *(np.asarray(a).reshape(1, -1) for a in (do, q, k, v, o, lse)))
    assert _ints(got) == _ints(np.concatenate([a.ravel() for a in want]))


def test_the_eager_softmax_is_the_reference():
    x = _f32(2, 2)
    got = evaluate_words(bind(A.SoftmaxWarp, width=2), x)
    assert [_ints(r) for r in got] == [R.softmax(r.tolist()) for r in x]
    s, n = _bf16(2, 2, scale=4.0), np.array([[1], [2]], np.uint64)
    got = evaluate_words(bind(A.CausalAttentionSoftmaxRow, keys=2, width=64), s, n)
    assert [_ints(r) for r in got] == [sum(R.softmax_row(s[i].tolist(), int(n[i, 0]), 64), []) for i in range(2)]


def test_the_eager_backward_rows_are_the_reference():
    g, y = _f32(2, 2), np.array([R.softmax(r.tolist()) for r in _f32(2, 2)], np.uint64)
    got = evaluate_words(bind(A.SoftmaxWarpBackward, width=2), g, y)
    assert [_ints(r) for r in got] == [R.softmax_backward(a.tolist(), b.tolist()) for a, b in zip(g, y)]
    dp = _bf16(2, 2)
    got = evaluate_words(bind(A.CausalAttentionBackwardSoftmaxRow, keys=2, width=64), dp, y)
    assert [_ints(r) for r in got] == [R.softmax_row_backward(dp[i].tolist(), y[i].tolist(), 64) for i in range(2)]
    h = _bf16(2, 3, 4)
    got = evaluate_words(bind(A.CausalAttentionBackwardHeadSum, repeats=3, width=4), h.reshape(2, -1))
    assert [_ints(r) for r in got] == [R.head_sum(h[i].tolist()) for i in range(2)]


@pytest.mark.slow
def test_eager_attention_is_the_replaced_blocks_with_rope_outside():
    """The eager forward on RoPE'd q and k, and its backward with RoPE's backward after it, give every word the replaced blocks
    give, which apply RoPE inside: the only check of the eager operations' bmm's, transposes and head sums together."""
    from op_circuits.registry import torch_attention as TA

    N, NH, KVH, D = 16, 2, 1, 16
    q, k, v, cs, do = _bf16(1, N * NH * D), _bf16(1, N * KVH * D), _bf16(1, N * KVH * D), _bf16(1, N * D), _bf16(1, N * NH * D)
    n = np.arange(1, N + 1, dtype=np.uint64).reshape(1, N)
    old = _ints(evaluate_words(bind(TA.EagerAttentionTorch, N=N, NH=NH, KVH=KVH, D=D), q, k, v, cs, n))
    a, b, c = N * NH * D, 2 * N * NH * D, 2 * N * NH * D + N * KVH * D
    qe, ke, saved = np.array([old[a:b]], np.uint64), np.array([old[b:c]], np.uint64), old[c:]
    eager = dict(routine="eager", keys=N, heads=NH, kv_heads=KVH, width=D)
    new = _ints(evaluate_words(bind(A.CausalAttention, **eager, tile=None, split=None), qe, ke, v, n))
    assert new == old[:a] + saved
    y, p = (np.array([saved[:N * NH * N]], np.uint64), np.array([saved[N * NH * N:]], np.uint64))
    old = _ints(evaluate_words(bind(TA.EagerAttentionTorchBackward, N=N, NH=NH, KVH=KVH, D=D), do, qe, ke, v, y, p, cs))
    new = np.asarray(evaluate_words(bind(A.CausalAttentionBackward, **eager, query_tile=None, tile=None, buffers=None),
                                    do, qe, ke, v, y, p)).ravel()
    rope = bind(TA.RopeHfBackward, D=D)
    dq = evaluate_words(rope, new[:a].reshape(N * NH, D), np.repeat(cs.reshape(N, D), NH, axis=0))
    dk = evaluate_words(rope, new[a:a + N * KVH * D].reshape(N * KVH, D), np.repeat(cs.reshape(N, D), KVH, axis=0))
    assert old == _ints(dq) + _ints(dk) + _ints(new[a + N * KVH * D:])


@pytest.mark.parametrize("old,new", [
    ("RepeatKvBackward_v1{NREP=3,N=4}", "CausalAttentionBackwardHeadSum_v1{repeats=3,width=4}"),
    ("Fa2TrainBwdDkDv_v2{D=32}", "CausalAttentionBackwardKeyEnd_v1{width=32}"),
])
def test_lowering_is_the_replaced_definitions(old, new):
    a, b = L.compare(old, new)
    assert (a.ands, a.type) == (b.ands, b.type)


def test_launch():
    fwd = "aten._scaled_dot_product_flash_attention"
    flags = dict(causal=True, dropout=0.0, scale=None, sms=188)
    defn, s = A.launch(fwd, (2, 12, 1024, 64), "bfloat16", **flags)
    assert defn is A.CausalAttention and (s["tile"], s["split"]) == (128, None)
    assert A.launch(fwd, (2, 8, 1024, 64), "bfloat16", **flags)[1]["split"] == (4, 1)
    defn, s = A.launch(fwd + "_backward", (2, 8, 1024, 64), "bfloat16", **flags, deterministic=True)
    assert defn is A.CausalAttentionBackward and (s["query_tile"], s["tile"], s["buffers"]) == (64, 128, 8)
    assert A.launch(fwd + "_backward", (2, 24, 1024, 64), "bfloat16", **flags, deterministic=True)[1]["buffers"] == 4
    for shape, dtype, kw in [((2, 8, 1024, 128), "bfloat16", {}), ((2, 8, 1024, 64), "float16", {}),
                             ((2, 8, 512, 64), "bfloat16", {}), ((2, 8, 1024, 64), "bfloat16", {"dropout": 0.1})]:
        with pytest.raises(ValueError):
            A.launch(fwd, shape, dtype, **{**flags, **kw})
    with pytest.raises(ValueError, match="deterministic"):
        A.launch(fwd + "_backward", (2, 8, 1024, 64), "bfloat16", **flags)
    assert "one head" in A.CausalAttention.refuse({"routine": "flash_attention_2", "heads": 2})
    assert "None under eager" in A.CausalAttention.refuse({"routine": "eager", "tile": 16})
