"""`Gather_v1`, `GatherRows_v1` and `GatherSettings_v1`: the reference's settings route a selection, the gates against the
reference, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.select import gather as G
from operations.select import gather_reference as R

RNG = np.random.default_rng(5)


def _word(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint64) << np.arange(bits.shape[-1], dtype=np.uint64)).sum(axis=-1)


@pytest.mark.parametrize("N,K", [(9, 8), (20, 16), (33, 8), (7, 7)])
def test_reference_settings_route_the_selection(N, K):
    rows = RNG.integers(0, 1 << 16, size=(N, 2))
    members = np.sort(RNG.permutation(N)[:K])
    mask = np.zeros(N, np.int64)
    mask[members] = 1
    assert np.array_equal(R.gather_rows(R.gather_settings(mask, K), rows, size=N, k=K, network="butterfly"), rows[members])
    order = RNG.permutation(N)[:K]
    assert np.array_equal(R.gather_rows(np.array(R.waksman_settings(order, N)), rows, size=N, k=K, network="waksman"), rows[order])


@pytest.mark.parametrize("format,rows", [("bf16", 7), ("bf16", 1030), ("f32", 5), ("e4m3", 3), ("i32", 6)])
def test_gather_gates_are_the_column_at_the_index(format, rows):
    bits, fill = G.FORMATS[format]
    index = np.array([0, rows - 1, rows, 0xFFFFFFFF, *RNG.integers(0, rows, size=12)], np.uint64)
    column = RNG.integers(0, 1 << bits, size=(len(index), rows), dtype=np.uint64)
    got = evaluate_words(bind(G.Gather, rows=rows, format=format), index, column)
    want = np.where(index < rows, column[np.arange(len(index)), np.minimum(index, rows - 1)], fill)
    assert np.array_equal(np.asarray(got).reshape(-1), want)


@pytest.mark.parametrize("network,T_,N,K,W,E", [("butterfly", 9, 9, 8, 2, 16), ("butterfly", 6, 9, 4, 1, 32),
                                                 ("waksman", 9, 9, 8, 2, 16), ("waksman", 7, 7, 5, 3, 8)])
def test_rows_gates_are_the_reference(network, T_, N, K, W, E):
    n, s = 16, R.switches(N, K, network)
    sw = RNG.integers(0, 2, size=(n, s))
    rows = RNG.integers(0, 1 << E, size=(n, N, W), dtype=np.uint64)
    t = bind(G.GatherRows, rows=T_, size=N, k=K, width=W, word_bits=E, network=network)
    args = (rows[:, :T_], rows[:, T_:]) if T_ < N else (rows,)
    got = evaluate_words(t, _word(sw)[:, None], *args)
    assert np.array_equal(got.reshape(n, K, W), R.gather_rows(sw, *args, size=N, k=K, network=network))


def test_settings_gates_are_the_reference():
    N, K = 9, 4
    masks = RNG.integers(0, 2, size=(32, N))
    got = evaluate_words(bind(G.GatherSettings, size=N, k=K), _word(masks)[:, None])
    assert np.array_equal(got.reshape(-1), _word(R.gather_settings(masks, K)))


def test_launch():
    assert G.launch(5000, 2048, 576, 8) == (dict(size=6144, k=2048), dict(rows=5000, size=6144, k=2048, width=576, word_bits=8, network="butterfly"))


