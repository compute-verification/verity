"""`flash.FlashAttentionHead` and `flash_backward.FlashAttentionBackward`: their references against the captured kernels' words
and the word Definitions they replace, their gates against their references, their lowering against the replaced Definitions',
and their launch rules."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words
from verity.circuits.evaluation.reference import evaluate

from operations.attention import flash as F
from operations.attention import flash_backward as FB
from operations.attention import flash_backward_reference as RB
from operations.attention import flash_reference as R
from tests.library.circuits import lowering_compare as L

FIXTURES = Path(__file__).parent / "fixtures"
RNG = np.random.default_rng(11)


def _bf16(*shape: int, scale: float = 1.0) -> np.ndarray:
    return ((RNG.standard_normal(shape) * scale).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_head_reference_is_the_captured_kernels_words():
    d = np.load(FIXTURES / "fa2_train_sm120.npz")
    for case in sorted({k.rsplit("/", 1)[0] for k in d.files}):
        tile, split = (256, True) if case.startswith("s/") else (128, False)
        k, v = d[f"{case}/k"].tolist(), d[f"{case}/v"].tolist()
        for i, r in enumerate(d[f"{case}/rows"].tolist()):
            n = (r // tile + 1) * tile
            pad = [[0] * len(k[0])] * max(0, n - len(k))
            o, lse = R.head_row(d[f"{case}/q"][i].tolist(), (k + pad)[:n], (v + pad)[:n], r, tile, split)
            assert (o, lse) == (_ints(d[f"{case}/o"][i]), int(d[f"{case}/lse"][i])), (case, r)


def test_the_backward_reference_is_the_captured_kernels_dq():
    d = np.load(FIXTURES / "fa2_train_bwd_sm120.npz")
    tile = 128
    for case in sorted({k.rsplit("/", 1)[0] for k in d.files if k.startswith("rows/")}):
        k, v = d[f"{case}/k"].tolist(), d[f"{case}/v"].tolist()
        for i, r in enumerate(d[f"{case}/rows"].tolist()):
            q, do = d[f"{case}/q"][i].tolist(), d[f"{case}/do"][i].tolist()
            pre = RB.row_sum(do, d[f"{case}/o"][i].tolist(), int(d[f"{case}/lse"][i]))
            parts = [RB.backward_row(q, k[b * tile:(b + 1) * tile], v[b * tile:(b + 1) * tile], do, *pre,
                                     min(tile, r - b * tile + 1))[2] for b in range(r // tile + 1)]
            assert RB.query_end(parts, int(d[f"{case}/ns"])) == _ints(d[f"{case}/dq"][i]), (case, r)


@pytest.mark.parametrize("split", [False, True])
def test_the_head_reference_is_the_replaced_words(split):
    from op_circuits.registry import fa2_train as OLD

    D, BN = 16, 16
    q, k, v = _bf16(D), _bf16(2 * BN, D, scale=3.0), _bf16(2 * BN, D)
    old = bind(OLD.Fa2TrainSplitRow, D=D, BN=BN, NS=2, NVIS=5) if split else bind(OLD.Fa2TrainRow, D=D, BN=BN, NB=2, NVIS=5)
    o, lse = R.head_row(q.tolist(), k.tolist(), v.tolist(), BN + 4, BN, split)
    assert _ints(evaluate(old, _ints(q), _ints(k), _ints(v))) == o + [lse]


def test_the_backward_reference_is_the_replaced_words():
    from op_circuits.registry import fa2_train_bwd as OLD

    T, D, BM, BN, NS = 32, 32, 16, 16, 2
    q, k, v, do = (_bf16(T, D) for _ in range(4))
    o, lse = R.flash_attention_head(q.tolist(), k.tolist(), v.tolist(), BN)
    want = RB.flash_attention_backward(do.tolist(), q.tolist(), k.tolist(), v.tolist(), o.tolist(), lse.tolist(), BM, BN, NS)
    got = evaluate(bind(OLD.Fa2TrainBwdHead, T=T, D=D, BM=BM, BN=BN, NS=NS), *(_ints(a) for a in (do, q, k, v, o, lse)))
    assert _ints(got) == _ints(np.concatenate([a.ravel() for a in want]))


@pytest.mark.parametrize("split", [None, (4, 1)])
def test_the_head_gates_are_the_reference(split):
    D, BN, n = 16, 16, 2
    q, k, v = _bf16(n, D), _bf16(n, BN, D, scale=3.0), _bf16(n, BN, D)
    got = evaluate_words(bind(F.FlashAttentionHeadRow, width=D, tile=BN, tiles=1, visible=5, split=split), q, k.reshape(n, -1),
                         v.reshape(n, -1))
    for i in range(n):
        o, lse = R.head_row(q[i].tolist(), k[i].tolist(), v[i].tolist(), 4, BN, split is not None)
        assert _ints(got[i]) == o + [lse]


def test_the_backward_gates_are_the_reference():
    T, D = 16, 32
    q, k, v, do = (_bf16(T, D) for _ in range(4))
    o, lse = R.flash_attention_head(q.tolist(), k.tolist(), v.tolist(), 16)
    want = RB.flash_attention_backward(do.tolist(), q.tolist(), k.tolist(), v.tolist(), o.tolist(), lse.tolist(), 16, 16, 1)
    t = bind(FB.FlashAttentionBackward, keys=T, width=D, query_tile=16, tile=16, buffers=1)
    got = evaluate_words(t, *(np.asarray(a).reshape(1, -1) for a in (do, q, k, v, o, lse)))
    assert _ints(got) == _ints(np.concatenate([a.ravel() for a in want]))


def test_lowering_is_the_replaced_definition():
    a, b = L.compare("Fa2TrainBwdDkDv_v2{D=32}", "FlashAttentionBackwardKeyEnd_v1{width=32}")
    assert (a.ands, a.type) == (b.ands, b.type)


def test_launch():
    flags = dict(causal=True, dropout=0.0, scale=None, sms=188)
    assert F.head_launch((2, 12, 1024, 64), "bfloat16", **flags) == {"keys": 1024, "width": 64, "tile": 128, "split": None}
    assert F.head_launch((2, 8, 1024, 64), "bfloat16", **flags)["split"] == (4, 1)
    s = FB.launch((2, 8, 1024, 64), "bfloat16", **flags, deterministic=True)
    assert (s["query_tile"], s["tile"], s["buffers"]) == (64, 128, 8)
    assert FB.launch((2, 24, 1024, 64), "bfloat16", **flags, deterministic=True)["buffers"] == 4
    for shape, dtype, kw in [((2, 8, 1024, 128), "bfloat16", {}), ((2, 8, 1024, 64), "float16", {}),
                             ((2, 8, 512, 64), "bfloat16", {}), ((2, 8, 1024, 64), "bfloat16", {"dropout": 0.1})]:
        with pytest.raises(ValueError):
            F.head_launch(shape, dtype, **{**flags, **kw})
    with pytest.raises(ValueError, match="deterministic"):
        FB.launch((2, 8, 1024, 64), "bfloat16", **flags, deterministic=False)
    assert "whole tiles" in F.FlashAttentionHead.refuse({"keys": 40, "tile": 16})
