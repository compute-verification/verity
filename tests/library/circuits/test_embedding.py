"""`TokenEmbedding_v1`: its reference against the word Definitions it replaces, its gates against its reference, and its lowering
against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations import embedding as E
from operations import embedding_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(11)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


def _tokens(n: int, V: int, start: int) -> np.ndarray:
    edges = np.array([0, V - 1, V, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, start, start + V - 1, start + V, max(start - 1, 0)], np.int64)
    return np.concatenate([edges, RNG.integers(max(start - 4, 0), start + V + 4, size=n)])[:n].astype(np.uint32)


def _table(n: int, V: int, H: int) -> np.ndarray:
    return RNG.integers(0, 1 << 16, size=(n, V, H), dtype=np.uint16)


@pytest.mark.parametrize("V,H,start", [(16, 3, None), (16, 3, 16), (16, 3, 0)])
def test_reference_is_the_replaced_word_definitions(V, H, start):
    from op_circuits.registry import b1, b1_tp2
    from verity.circuits.evaluation.reference import evaluate

    n = 24
    tok, table = _tokens(n, V, start or 0), _table(n, V, H)
    old = bind(b1.Embedding, V=V, H=H) if start is None else bind(b1_tp2.EmbeddingShard, VS=V, H=H, START=start)
    want = np.array([evaluate(old, int(t), [int(x) for x in tb.ravel()]) for t, tb in zip(tok, table)], np.uint16)
    assert np.array_equal(R.embedding(tok, table, start), want)


@pytest.mark.parametrize("V,H,start", [(16, 3, None), (16, 3, 16), (40, 2, 8)])
def test_gates_are_the_reference(V, H, start):
    n = 48
    tok, table = _tokens(n, V, start or 0), _table(n, V, H)
    got = evaluate_words(bind(E.TokenEmbedding, rows=V, width=H, start=start), tok, table.reshape(n, V * H))
    assert np.array_equal(got, R.embedding(tok, table, start))


@pytest.mark.parametrize("module,key,statics", [
    ("boolean_gather", "Embedding_v2{V=64,H=16}", dict(rows=64, width=16, start=None)),
    ("boolean_sigma", "EmbeddingShard_v2{VS=16,H=2,START=16}", dict(rows=16, width=2, start=16)),
])
def test_lowering_is_the_replaced_definitions(module, key, statics):
    got = L.lower(bind(E.TokenEmbedding, **statics))
    assert (got.ands, got.type) == (_pin(module, key)["and"], _pin(module, key)["type"]), key


def test_launch():
    assert E.launch(1000, 64, 1, 0) == {"rows": 1000, "width": 64, "start": None}
    assert E.launch(500, 64, 2, 1) == {"rows": 500, "width": 64, "start": 500}


def test_position_mask_is_the_replaced_definition():
    from verity.circuits.evaluation import evaluate

    from op_circuits.registry import mtp_draft as M

    pos = np.array([[0], [1], [1 << 63], [(1 << 64) - 1], [1 << 32]], np.uint64)
    x = np.random.default_rng(2).integers(0, 1 << 16, size=(5, 4), dtype=np.uint64)
    got = evaluate_words(bind(E.EmbeddingPositionMask, width=4), pos, x)
    assert got.tolist() == [list(evaluate(bind(M.MtpEhZero, H=4), int(p[0]), [int(v) for v in r])) for p, r in zip(pos, x)]
    old, new = L.lower(bind(L.sigma(bind(M.MtpEhZero, H=4)))), L.lower(bind(E.EmbeddingPositionMask, width=4))
    assert (old.ands, old.type) == (new.ands, new.type)


def test_draft_norm_is_the_replaced_definition():
    from verity.circuits.evaluation import evaluate
    from verity.circuits.ops import fp32 as W

    from op_circuits.registry import mtp_draft as M

    rng, eps = np.random.default_rng(3), 1e-5
    pos = np.array([[0], [1], [1 << 63], [7]], np.uint64)
    e, p, ew, hw = ((rng.standard_normal((4, 64)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint64) for _ in range(4))
    eps_words = np.full((4, 1), W.bits_of(np.float32(eps)), np.uint64)
    got = evaluate_words(bind(E.DraftEmbeddingNorm, width=64, block=64, warps=1), pos, e, p, ew, hw, eps_words)
    old = bind(M.MtpEhNorm, H=64, BLOCK=64, WARPS=1, EPS=eps)
    assert np.asarray(got).tolist() == [list(evaluate(old, int(pos[i, 0]), *([int(v) for v in a[i]] for a in (e, p, ew, hw))))
                                         for i in range(4)]
