"""`StoppingRule_v1` and `StoppingCheck_v1`: the reference on stated requests and the gates against the reference."""
from __future__ import annotations

import random

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import stop as S
from operations.sample import stop_reference as R

RNG = random.Random(11)


def _cases(T: int, K: int, n: int = 64) -> list[tuple]:
    out = []
    for _ in range(n):
        stops = [RNG.choice([3, 5, 0xFFFFFFFF, RNG.getrandbits(32)]) for _ in range(K)]
        ids = [RNG.choice(stops + [1, 2, RNG.getrandbits(32)]) for _ in range(T)]
        out.append((ids, RNG.choice([0, 1, T - 1, T, 100, 0x80000000, RNG.getrandbits(32)]), stops,
                    RNG.choice([0, 10, 0xFFFFFFFF, RNG.getrandbits(32)]), RNG.choice([3, 12, 131072, RNG.getrandbits(32)])))
    return out


@pytest.mark.parametrize("ids,max_tokens,stops,prompt_length,model_length,want", [
    ([1, 2, 7, 1], 16, [7], 3, 64, (3, 1)),      # a stop id ends it
    ([1, 2, 3, 4], 2, [7], 0, 64, (2, 2)),       # max_tokens does
    ([1, 2, 3, 4], 100, [7], 61, 64, (3, 3)),    # the model's length does
    ([1, 2, 3, 4], 16, [7], 0, 64, (4, 0)),      # nothing does within the ids
])
def test_reference(ids, max_tokens, stops, prompt_length, model_length, want):
    assert R.stop_rule(ids, max_tokens, stops, prompt_length, model_length) == want
    assert R.stop_packed(ids, max_tokens, stops, prompt_length, model_length) == want[0] + (want[1] << R.N_BITS)
    for finish in (1, 2, 3):
        assert R.stop_check(ids[:want[0]], tuple(stops), max_tokens, prompt_length, model_length, finish) == (finish == want[1])


@pytest.mark.parametrize("output", S.OUTPUTS)
def test_gates_are_the_reference(output):
    T, K = 5, 2
    cases = _cases(T, K, 128)
    cols = [np.array([c[i] for c in cases], dtype=np.uint64) for i in range(5)]
    got = evaluate_words(bind(S.StoppingRule, length=T, stop_count=K, output=output), *cols)
    ref = R.stop_rule if output == "pair" else R.stop_packed
    want = np.array([ref(*c) for c in cases], dtype=np.uint64)
    assert np.array_equal(np.asarray(got).reshape(len(cases), -1), want.reshape(len(cases), -1))


def test_check_gates_are_the_reference():
    statics = dict(length=4, stops=(2, 7), max_tokens=16, prompt_length=3, model_length=64, finish=1)
    ids = np.array([[RNG.choice([2, 7, 9, 1]) for _ in range(4)] for _ in range(64)], dtype=np.uint64)
    got = evaluate_words(bind(S.StoppingCheck, **statics), ids)
    want = [R.stop_check([int(x) for x in row], (2, 7), 16, 3, 64, 1) for row in ids]
    assert np.asarray(got).reshape(-1).tolist() == want
