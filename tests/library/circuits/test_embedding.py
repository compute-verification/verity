"""`TokenEmbedding_v1`, `EmbeddingPositionMask_v1` and `DraftEmbeddingNorm_v1`: the gates against the reference, and the
launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations import embedding as E
from operations import embedding_reference as R

RNG = np.random.default_rng(11)


def _tokens(n: int, V: int, start: int) -> np.ndarray:
    edges = np.array([0, V - 1, V, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, start, start + V - 1, start + V, max(start - 1, 0)], np.int64)
    return np.concatenate([edges, RNG.integers(max(start - 4, 0), start + V + 4, size=n)])[:n].astype(np.uint32)


def _table(n: int, V: int, H: int) -> np.ndarray:
    return RNG.integers(0, 1 << 16, size=(n, V, H), dtype=np.uint16)


@pytest.mark.parametrize("V,H,start", [(16, 3, None), (16, 3, 16), (40, 2, 8)])
def test_gates_are_the_reference(V, H, start):
    n = 48
    tok, table = _tokens(n, V, start or 0), _table(n, V, H)
    got = evaluate_words(bind(E.TokenEmbedding, rows=V, width=H, start=start), tok, table.reshape(n, V * H))
    assert np.array_equal(got, R.embedding(tok, table, start))


def test_launch():
    assert E.launch(1000, 64, 1, 0) == {"rows": 1000, "width": 64, "start": None}
    assert E.launch(500, 64, 2, 1) == {"rows": 500, "width": 64, "start": 500}


def test_position_mask_gates_are_the_reference():
    pos = np.array([0, 1, 1 << 63, (1 << 64) - 1, 1 << 32], np.uint64)
    x = RNG.integers(0, 1 << 16, size=(5, 4), dtype=np.uint64)
    assert np.array_equal(evaluate_words(bind(E.EmbeddingPositionMask, width=4), pos, x), R.position_mask(pos, x))


@pytest.mark.slow
def test_draft_norm_gates_are_the_reference():
    pos = np.array([0, 1, 1 << 63, 7], np.uint64)
    e, p, ew, pw = ((RNG.standard_normal((4, 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint64) for _ in range(4))
    eps = int(np.float32(1e-5).view(np.uint32))
    got = evaluate_words(bind(E.DraftEmbeddingNorm, width=64, block=64, warps=1), pos, e, p, ew, pw, np.full(4, eps, np.uint64))
    want = [R.draft_norm(int(pos[i]), e[i], p[i], ew[i], pw[i], eps, block=64, warps=1) for i in range(4)]
    assert np.array_equal(got, want)
