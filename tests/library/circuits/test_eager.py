"""`eager.EagerAttention` and `eager_backward.EagerAttentionBackward`: their gates, and their rows', against `eager_reference`."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.attention import eager as E
from operations.attention import eager_backward as EB
from operations.attention import eager_reference as R

RNG = np.random.default_rng(12)


def _bf16(*shape: int, scale: float = 1.0) -> np.ndarray:
    return ((RNG.standard_normal(shape) * scale).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _f32(*shape: int) -> np.ndarray:
    return RNG.standard_normal(shape).astype(np.float32).view(np.uint32).astype(np.uint64)


def _ints(a) -> list[int]:
    return [int(x) for x in np.asarray(a).ravel()]


def test_the_softmax_rows_are_the_reference():
    s, n = _bf16(2, 2, scale=4.0), np.array([[1], [2]], np.uint64)
    got = evaluate_words(bind(E.EagerAttentionSoftmaxRow, keys=2, width=64), s, n)
    assert [_ints(r) for r in got] == [sum(R.softmax_row(s[i].tolist(), int(n[i, 0]), 64), []) for i in range(2)]


def test_the_backward_rows_are_the_reference():
    y = np.array([R.softmax_warp(r.tolist()) for r in _f32(2, 2)], np.uint64)
    dp = _bf16(2, 2)
    got = evaluate_words(bind(EB.EagerAttentionBackwardSoftmaxRow, keys=2, width=64), dp, y)
    assert [_ints(r) for r in got] == [R.softmax_row_backward(dp[i].tolist(), y[i].tolist(), 64) for i in range(2)]
    h = _bf16(2, 3, 4)
    got = evaluate_words(bind(EB.EagerAttentionBackwardHeadSum, repeats=3, width=4), h.reshape(2, -1))
    assert [_ints(r) for r in got] == [R.head_sum(h[i].tolist()) for i in range(2)]


@pytest.mark.slow
def test_eager_attention_and_its_backward_are_the_reference():
    """The only check of the bmm's, transposes and head sums together."""
    N, NH, KVH, D = 16, 2, 1, 16
    q, k, v, do = _bf16(N, NH, D), _bf16(N, KVH, D), _bf16(N, KVH, D), _bf16(N, NH, D)
    n = np.arange(1, N + 1, dtype=np.uint64)
    statics = dict(keys=N, heads=NH, kv_heads=KVH, width=D)
    o, y, p = R.eager_attention(q, k, v, n)
    got = evaluate_words(bind(E.EagerAttention, **statics), *(a.reshape(1, -1) for a in (q, k, v, n)))
    assert _ints(got) == _ints(o) + _ints(y) + _ints(p)
    got = evaluate_words(bind(EB.EagerAttentionBackward, **statics), *(a.reshape(1, -1) for a in (do, q, k, v, y, p)))
    assert _ints(got) == sum((_ints(g) for g in R.eager_attention_backward(do, q, k, v, y, p)), [])
