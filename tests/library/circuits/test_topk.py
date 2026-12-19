"""`TopK_v1`: its gates against its reference, the units of a long counted mask against the mask, and its launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits import boolean as BL
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_bits, evaluate_words

from operations.select import topk as T
from operations.select import topk_reference as R

RNG = np.random.default_rng(11)
EDGES = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x3F800000, 0xBF800000], np.uint32)


def _scores(rows: int, n: int) -> np.ndarray:
    """f32 words with ties: a few distinct values, edges among them."""
    pool = np.concatenate([EDGES, RNG.integers(0, 1 << 32, size=8, dtype=np.uint64).astype(np.uint32)])
    return pool[RNG.integers(0, len(pool), size=(rows, n))]


def _bits(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint64) << np.arange(mask.shape[-1], dtype=np.uint64)).sum(axis=-1)


@pytest.mark.parametrize("out,counted", [("mask", False), ("mask", True), ("row", False), ("check", False)])
def test_gates_are_the_reference(out, counted):
    N, K, rows = 12, 5, 24
    s = _scores(rows, N)
    t = bind(T.TopK, keys=N, k=K, output=out, counted=counted)
    if out == "mask" and counted:
        n = RNG.integers(0, N + 2, size=rows).astype(np.uint32)
        assert np.array_equal(evaluate_words(t, s, n).reshape(-1), _bits(R.mask(s, K, n)))
    elif out == "mask":
        assert np.array_equal(evaluate_words(t, s).reshape(-1), _bits(R.mask(s, K)))
    elif out == "row":
        assert np.array_equal(evaluate_words(t, s), R.row(s, K))
    else:
        order = R.row(s, K)
        order[::3, [0, 1]] = order[::3, [1, 0]]
        order[1::3, 2] = N
        assert np.array_equal(evaluate_words(t, s, order).reshape(-1), R.check(s, order, K))


def test_short_row_gates_are_the_reference():
    lengths = np.array([0, 1, 3, 8, 9, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32)
    got = evaluate_words(bind(T.TopK, keys=8, k=8, output="short_row", counted=False), lengths)
    assert np.array_equal(got, R.short_row(lengths, 8))


def test_launch():
    assert T.launch(2048, 2048) == (dict(keys=2048, k=2048, output="short_row", counted=False),)
    assert T.launch(5000, 2048) == (dict(keys=5000, k=2048, output="row", counted=False),
                                    dict(keys=6144, k=2048, output="mask", counted=True))
    assert T.launch(4096, 2048)[1] == dict(keys=4096, k=2048, output="mask", counted=False)


def _leaves(words) -> np.ndarray:
    w = np.asarray(words, np.uint64)
    return ((w[..., None] >> np.arange(32, dtype=np.uint64)) & np.uint64(1)).astype(np.uint8).reshape(len(w), -1)


@pytest.mark.parametrize("keys,k,block", [(14, 4, 8), (18, 4, 8), (9, 1, 4)])
def test_the_units_compose_to_the_counted_mask(keys, k, block):
    """Each unit of `mask_units` on its block of the row, the length and its writers' outputs: two blocks, a last block
    joined to the one before, and k = 1."""
    rows = 16
    s, n = _scores(rows, keys), RNG.integers(0, keys + 2, size=rows).astype(np.uint32)
    out, mask = {}, []
    for u in T.mask_units(keys, k, block):
        lo, hi = u.keys
        args = [_leaves(s[:, lo:hi]), _leaves(n)] if hi else []
        got = np.asarray(evaluate_bits(u.definition, *args, *(out[writer][i] for _, writer, i in u.wires))).reshape(rows, -1)
        ret = u.definition.signature()[1]
        ends = np.cumsum([sum(BL.elements(f)) for f in getattr(ret, "fields", None) or (ret,)])
        out[u.name] = np.split(got, ends[:-1], axis=1)
        if u.name[0] == "mask":
            assert not got[:, hi - lo:].any()
            mask.append(got[:, :hi - lo])
    assert np.array_equal(np.concatenate(mask, axis=1), R.mask(s, k, n))


def test_mask_cut():
    assert T.mask_cut(bind(T.TopK, keys=T.WHOLE_MAX, k=2048, output="mask", counted=True)) is None
    assert T.mask_cut(bind(T.TopK, keys=131072, k=2048, output="mask", counted=False)) is None
    units = T.mask_cut(bind(T.TopK, keys=131072, k=2048, output="mask", counted=True))
    assert sum(n for _, n in units) == 5 * 8 + 4
