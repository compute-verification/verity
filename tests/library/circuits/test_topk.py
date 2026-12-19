"""`TopK_v1`: its reference against the Definitions it replaces, its gates against its reference, and its lowering against the
replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.select import topk as T
from operations.select import topk_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)
EDGES = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001, 0x3F800000, 0xBF800000], np.uint32)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _scores(rows: int, n: int) -> np.ndarray:
    """f32 words with ties: a few distinct values, edges among them."""
    pool = np.concatenate([EDGES, RNG.integers(0, 1 << 32, size=8, dtype=np.uint64).astype(np.uint32)])
    return pool[RNG.integers(0, len(pool), size=(rows, n))]


def _bits(mask: np.ndarray) -> np.ndarray:
    return (mask.astype(np.uint64) << np.arange(mask.shape[-1], dtype=np.uint64)).sum(axis=-1)


def test_reference_is_the_replaced_definitions():
    from op_circuits.registry import boolean_dsa as D
    from op_circuits.registry import dsa_topk as O

    N, K = 37, 9
    s = _scores(40, N)
    n = RNG.integers(0, N + 3, size=40)
    mask, counted, row = R.mask(s, K), R.mask(s, K, n), R.row(s, K)
    for i, x in enumerate(s):
        want = O.topk_set([int(v) for v in x], K)
        assert set(np.flatnonzero(mask[i])) == want
        assert list(row[i]) == sorted(want)
        assert set(np.flatnonzero(counted[i])) == O.topk_set([int(v) for v in x[:n[i]]], min(K, int(n[i])))
        order = row[i].copy()
        assert R.check(x, order, K) == O.canonical_ok([int(v) for v in x], order, K) == 1
        order[[0, 1]] = order[[1, 0]]
        assert R.check(x, order, K) == O.canonical_ok([int(v) for v in x], order, K) == 0
    lengths = np.array([0, 1, 5, 16, 17, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32)
    assert np.array_equal(R.short_row(lengths, 16), evaluate_words(bind(D.DsaTopKShortRowV2, TOPK=16), lengths))


@pytest.mark.parametrize("out,counted", [("mask", False), ("mask", True), ("row", False), ("members", False), ("check", False)])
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
    elif out == "members":
        m = R.mask(s, K, RNG.integers(K, N + 2, size=rows).astype(np.uint32))
        want = np.array([np.flatnonzero(r) for r in m], np.uint32)
        assert np.array_equal(evaluate_words(t, _bits(m)), want) and np.array_equal(R.members(m, K), want)
    else:
        order = R.row(s, K)
        order[::3, [0, 1]] = order[::3, [1, 0]]
        order[1::3, 2] = N
        assert np.array_equal(evaluate_words(t, s, order).reshape(-1), R.check(s, order, K))


def test_short_row_gates_are_the_reference():
    lengths = np.array([0, 1, 3, 8, 9, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF], np.uint32)
    got = evaluate_words(bind(T.TopK, keys=8, k=8, output="short_row", counted=False), lengths)
    assert np.array_equal(got, R.short_row(lengths, 8))


@pytest.mark.parametrize("module,key,statics", [
    ("boolean_dsa_topk_mask", "DsaTopKMaskCounted_v2{N=20,TOPK=16}", dict(keys=20, k=16, output="mask", counted=True)),
    ("boolean_dsa_topk_mask", "DsaTopKRow_v2{N=20,TOPK=16}", dict(keys=20, k=16, output="row", counted=False)),
    ("boolean_dsa", "DsaTopKShortRow_v2{TOPK=16}", dict(keys=16, k=16, output="short_row", counted=False)),
    ("boolean_dsa_topk", "DsaTopKLongRow_v2{N=20,TOPK=16}", dict(keys=20, k=16, output="check", counted=False)),
])
def test_lowering_is_the_replaced_definitions(module, key, statics):
    got = L.lower(bind(T.TopK, **statics))
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch():
    assert T.launch(2048, 2048) == (dict(keys=2048, k=2048, output="short_row", counted=False),)
    assert T.launch(5000, 2048) == T.launch(4097, 2048) == (dict(keys=6144, k=2048, output="mask", counted=True),
                                                            dict(keys=6144, k=2048, output="members", counted=False))
    assert T.launch(4096, 2048)[0] == dict(keys=4096, k=2048, output="mask", counted=False)
