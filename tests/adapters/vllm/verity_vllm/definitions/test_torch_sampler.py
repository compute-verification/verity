"""`registry.torch_sampler`: each Boolean Definition computes, word for word, its numpy twin (`numerics.torch_sampler_twins`)
on random words and on the special ones (NaN, ±inf, ±0, a row of -inf); the twins themselves are held to torch's CUDA
kernels only on a GPU, which no test here runs."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from verity_vllm.definitions.numerics import torch_kernels as TK
from verity_vllm.definitions.numerics import torch_sampler_twins as N
from verity_vllm.definitions.registry import torch_sampler as TS

F32_SPECIALS = np.array([0, 0x80000000, 1, 0x80000001, 0x007FFFFF, 0x7F7FFFFF, 0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000,
                         0xFFC00001, 0x3F800000, 0xBF800000], np.uint32)


def _f32(a) -> np.ndarray:
    return np.asarray(a, np.float32).view(np.uint32)


def _same(got, want) -> None:
    got, want = np.asarray(got, np.uint64), np.asarray(want, np.uint64)
    assert got.shape == want.shape and (got == want).all(), np.argwhere(got != want)[:5]


def _ev(d, *args) -> np.ndarray:
    return np.asarray(evaluate_words(d, *args))


def rows(rng, V: int) -> np.ndarray:
    """Two normal rows, then one with a NaN, one with +inf, one of -inf, one of ±0 and one of the specials at random."""
    x = _f32(rng.normal(0, 3, (7, V)))
    x[2, 77] = 0x7FC00000
    x[3, V // 2] = 0x7F800000
    x[4] = 0xFF800000
    x[5] = rng.choice(np.array([0, 0x80000000], np.uint32), V)
    x[6] = rng.choice(F32_SPECIALS, V)
    return x


def test_the_threads_order_covers_the_row_once() -> None:
    for V in (12256, 12288, 13312, 154880):
        order = N.ilp_order(V)
        assert sorted(order[order >= 0]) == list(range(V))
        assert sum(n for _, n, _ in TS.softmax_groups(V)) == TS.THREADS
        assert sum(n * (4 * (V // TS.SPAN) + t) for _, n, t in TS.softmax_groups(V)) == V
    assert TS.softmax_groups(154880) == [(0, 256, 4), (256, 768, 3)]


def test_a_lanes_max_and_sum_fold_its_elements_in_order() -> None:
    rng = np.random.default_rng(1)
    x, t = _f32(rng.normal(0, 3, (8, 2, 4))), _f32(rng.normal(0, 3, (8, 3)))
    x[1, 0, 1], x[2, 1, 2], t[5, 1] = 0x7FC00000, 0x7F800000, 0x80000000
    x[3], t[3] = 0xFF800000, 0xFF800000
    x[4], t[4] = rng.choice(F32_SPECIALS, (2, 4)), rng.choice(F32_SPECIALS, 3)
    mx = _f32(rng.normal(0, 3, 8))
    mx[3] = N.LOWEST

    def fold(el):
        m, s = np.full(8, N.LOWEST, np.uint32), np.zeros(8, np.uint32)
        for j in range(el.shape[1]):
            m, s = TK.fmaxf(m, el[:, j]), TK.add(s, N.expf(TK.add(el[:, j], TK.neg(mx))))
        return m, s

    m, s = fold(np.concatenate([x.reshape(8, -1), t], 1))
    _same(_ev(bind(TS.SoftmaxF32LaneMax, KL=2, T=3), x, t).reshape(-1), m)
    _same(_ev(bind(TS.SoftmaxF32LaneSum, KL=2, T=3), x, t, mx).reshape(-1), s)
    m, s = fold(x.reshape(8, -1))
    _same(_ev(bind(TS.SoftmaxF32LaneMax, KL=2, T=0), x).reshape(-1), m)
    _same(_ev(bind(TS.SoftmaxF32LaneSum, KL=2, T=0), x, mx).reshape(-1), s)


def test_an_output_is_the_epilogue() -> None:
    rng = np.random.default_rng(2)
    x = np.concatenate([_f32(rng.normal(0, 3, 32)), F32_SPECIALS])
    mx = np.concatenate([_f32(rng.normal(0, 3, 32)), rng.choice(F32_SPECIALS, len(F32_SPECIALS))])
    s = np.concatenate([_f32(rng.uniform(0, 400, 32)), rng.choice(F32_SPECIALS, len(F32_SPECIALS))])
    want = TK.div(N.expf(TK.add(x, TK.neg(mx))), s)
    _same(_ev(TS.SoftmaxF32Out, x, mx, s).reshape(-1), want)


@pytest.mark.slow
@pytest.mark.parametrize("V", [12256, 13312])
def test_a_row_is_torch_softmax(V: int) -> None:
    """A whole row at the least V the block kernel runs at (two groups of threads by their tail) and at one group, about
    15 s each: a row's thread order and trees are what nothing smaller reaches."""
    x = rows(np.random.default_rng(V), V)
    _same(_ev(bind(TS.SoftmaxF32Row, V=V), x).reshape(x.shape), N.softmax_rows(x))


@pytest.mark.parametrize("d,statics", [
    (TS.SoftmaxF32Row, {"V": 12252}), (TS.SoftmaxF32Row, {"V": 12258}), (TS.SoftmaxF32Rows, {"R": 0, "V": 12256}),
    (TS.SoftmaxF32Rows, {"R": 2, "V": 4096}), (TS.SoftmaxF32LaneMax, {"KL": 0, "T": 1}), (TS.SoftmaxF32LaneSum, {"KL": 2, "T": 5}),
], ids=lambda a: getattr(a, "name", repr(a)))
def test_bind_refuses_statics_outside_the_kernels_range(d, statics) -> None:
    with pytest.raises(ValueError, match="refuses this binding"):
        bind(d, **statics)
