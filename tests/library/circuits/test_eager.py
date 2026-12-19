"""`eager.EagerAttention` and `eager_backward.EagerAttentionBackward`: their rows' gates against `eager_reference`, both against
the replaced blocks with RoPE outside, and their lowering against the replaced Definitions'."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.attention import eager as E
from operations.attention import eager_backward as EB
from operations.attention import eager_reference as R
from tests.library.circuits import lowering_compare as L

RNG = np.random.default_rng(12)


def _bf16(*shape: int, scale: float = 1.0) -> np.ndarray:
    return ((RNG.standard_normal(shape) * scale).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _f32(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape).astype(np.float32).view(np.uint32).astype(np.uint64)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_softmax_rows_are_the_reference():
    x = _f32(2, 2)
    got = evaluate_words(bind(E.SoftmaxWarp, width=2), x)
    assert [_ints(r) for r in got] == [R.softmax(r.tolist()) for r in x]
    s, n = _bf16(2, 2, scale=4.0), np.array([[1], [2]], np.uint64)
    got = evaluate_words(bind(E.EagerAttentionSoftmaxRow, keys=2, width=64), s, n)
    assert [_ints(r) for r in got] == [sum(R.softmax_row(s[i].tolist(), int(n[i, 0]), 64), []) for i in range(2)]


def test_the_backward_rows_are_the_reference():
    g, y = _f32(2, 2), np.array([R.softmax(r.tolist()) for r in _f32(2, 2)], np.uint64)
    got = evaluate_words(bind(EB.SoftmaxWarpBackward, width=2), g, y)
    assert [_ints(r) for r in got] == [R.softmax_backward(a.tolist(), b.tolist()) for a, b in zip(g, y)]
    dp = _bf16(2, 2)
    got = evaluate_words(bind(EB.EagerAttentionBackwardSoftmaxRow, keys=2, width=64), dp, y)
    assert [_ints(r) for r in got] == [R.softmax_row_backward(dp[i].tolist(), y[i].tolist(), 64) for i in range(2)]
    h = _bf16(2, 3, 4)
    got = evaluate_words(bind(EB.EagerAttentionBackwardHeadSum, repeats=3, width=4), h.reshape(2, -1))
    assert [_ints(r) for r in got] == [R.head_sum(h[i].tolist()) for i in range(2)]


@pytest.mark.slow
def test_eager_attention_is_the_replaced_blocks_with_rope_outside():
    """The forward on RoPE'd q and k, and the backward with RoPE's backward after it, give every word the replaced blocks give,
    which apply RoPE inside: the only check of the bmm's, transposes and head sums together."""
    from op_circuits.registry import torch_attention as TA

    N, NH, KVH, D = 16, 2, 1, 16
    q, k, v, cs, do = _bf16(1, N * NH * D), _bf16(1, N * KVH * D), _bf16(1, N * KVH * D), _bf16(1, N * D), _bf16(1, N * NH * D)
    n = np.arange(1, N + 1, dtype=np.uint64).reshape(1, N)
    old = _ints(evaluate_words(bind(TA.EagerAttentionTorch, N=N, NH=NH, KVH=KVH, D=D), q, k, v, cs, n))
    a, b, c = N * NH * D, 2 * N * NH * D, 2 * N * NH * D + N * KVH * D
    qe, ke, saved = np.array([old[a:b]], np.uint64), np.array([old[b:c]], np.uint64), old[c:]
    statics = dict(keys=N, heads=NH, kv_heads=KVH, width=D)
    assert _ints(evaluate_words(bind(E.EagerAttention, **statics), qe, ke, v, n)) == old[:a] + saved
    y, p = np.array([saved[:N * NH * N]], np.uint64), np.array([saved[N * NH * N:]], np.uint64)
    old = _ints(evaluate_words(bind(TA.EagerAttentionTorchBackward, N=N, NH=NH, KVH=KVH, D=D), do, qe, ke, v, y, p, cs))
    new = np.asarray(evaluate_words(bind(EB.EagerAttentionBackward, **statics), do, qe, ke, v, y, p)).ravel()
    rope = bind(TA.RopeHfBackward, D=D)
    dq = evaluate_words(rope, new[:a].reshape(N * NH, D), np.repeat(cs.reshape(N, D), NH, axis=0))
    dk = evaluate_words(rope, new[a:a + N * KVH * D].reshape(N * KVH, D), np.repeat(cs.reshape(N, D), KVH, axis=0))
    assert old == _ints(dq) + _ints(dk) + _ints(new[a + N * KVH * D:])


def test_lowering_is_the_replaced_definition():
    a, b = L.compare("RepeatKvBackward_v1{NREP=3,N=4}", "EagerAttentionBackwardHeadSum_v1{repeats=3,width=4}")
    assert (a.ands, a.type) == (b.ands, b.type)
