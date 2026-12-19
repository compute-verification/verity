"""`SpeculativeAccept_v1` and `SpeculativeRecoveredToken_v1`: their gates against their references, and the launch rule."""
from __future__ import annotations

import numpy as np
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import speculative as P
from operations.sample import speculative_reference as R

RNG = np.random.default_rng(5)
N, K, V = 48, 3, 70


def _eq(a, b) -> bool:
    return np.array_equal(np.asarray(a).astype(np.int64) & 0xFFFFFFFF, np.asarray(b).astype(np.int64) & 0xFFFFFFFF)


def _flat(t) -> np.ndarray:
    return np.concatenate([np.asarray(t[0]).reshape(N, -1), np.asarray(t[1]).reshape(N, 1), np.asarray(t[2]).reshape(N, -1)], 1)


def test_greedy():
    target = RNG.integers(0, 4, size=(N, K + 1)).astype(np.uint32)
    drafts = RNG.integers(0, 4, size=(N, K)).astype(np.uint32)
    got = evaluate_words(bind(P.SpeculativeAccept, draft_count=K, mode="greedy", width=None), drafts, target)
    assert _eq(got, _flat(R.greedy(drafts, target)))


def test_greedy_rows():
    logits = RNG.integers(0, 1 << 16, size=(N, K + 1, V), dtype=np.uint16)
    logits[..., :8] = RNG.choice(np.array([0x7F80, 0x3F80, 0x7FC0, 0], np.uint16), size=(N, K + 1, 8))
    best = R.argmax(logits, "bf16", "skipped")
    drafts = np.where(RNG.random((N, K)) < 0.7, best[:, :K], RNG.integers(0, V, (N, K))).astype(np.uint32)
    got = evaluate_words(bind(P.SpeculativeAccept, draft_count=K, mode="greedy", width=V), drafts, logits)
    assert _eq(got, _flat(R.greedy(drafts, logits)))


def _rejection_inputs():
    x = RNG.integers(0, 1 << 32, size=(N, K, V), dtype=np.uint64).astype(np.uint32)
    x[RNG.random((N, K, V)) < 0.6] = np.float32(0.5).view(np.uint32)
    u = np.where(RNG.random((N, K)) < 0.9, RNG.random((N, K)), np.nan).view(np.uint64)
    d = np.where(RNG.random((N, K)) < 0.9, RNG.integers(0, V, (N, K)), RNG.integers(-3, V + 5, (N, K))).astype(np.int64)
    return x, u, d.astype(np.uint32), RNG.integers(0, V, (N, K)).astype(np.uint32), RNG.integers(0, V, N).astype(np.uint32)


def test_rejection():
    x, u, d, rec, bonus = _rejection_inputs()
    got = evaluate_words(bind(P.SpeculativeAccept, draft_count=K, mode="rejection", width=V), x, u, d, rec, bonus)
    assert _eq(got, R.rejection(x, u, d, rec, bonus))
    p = R.at_index(x, d)
    assert _eq(evaluate_words(bind(P.SpeculativeAccept, draft_count=K, mode="rejection", width=None), p, u, d, rec, bonus),
               R.rejection(p, u, d, rec, bonus))
    assert _eq(evaluate_words(bind(P.SpeculativeTargetProbability, width=V), x[:, 0], d[:, 0]), p[:, 0])


def test_recovered_token():
    v = 6
    t = RNG.random((N, v)).astype(np.float32).view(np.uint32)
    q = (1 / RNG.exponential(size=(N, v))).astype(np.float32).view(np.uint32)
    t[:4, :3] = np.float32(np.nan).view(np.uint32)
    t[4:8] = 0
    d = RNG.integers(-2, v + 2, N).astype(np.int64).astype(np.uint32)
    got = evaluate_words(bind(P.SpeculativeRecoveredToken, width=v), t, q, d)
    assert _eq(got, R.recovered_token(t, q, d))


def test_launch():
    assert P.launch(3, True) == dict(draft_count=3, mode="greedy", width=None)
    assert P.launch(1, False, 151936) == dict(draft_count=1, mode="rejection", width=151936)
