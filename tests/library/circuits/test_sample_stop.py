"""`StoppingRule_v1` and `StoppingCheck_v1`: the reference against the Definitions they replace, the gates against the
reference, and the lowering against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import stop as S
from operations.sample import stop_reference as R
from tests.library.circuits import lowering_compare as L

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = random.Random(11)


def _cases(T: int, K: int, n: int = 64) -> list[tuple]:
    out = []
    for _ in range(n):
        stops = [RNG.choice([3, 5, 0xFFFFFFFF, RNG.getrandbits(32)]) for _ in range(K)]
        ids = [RNG.choice(stops + [1, 2, RNG.getrandbits(32)]) for _ in range(T)]
        out.append((ids, RNG.choice([0, 1, T - 1, T, 100, 0x80000000, RNG.getrandbits(32)]), stops,
                    RNG.choice([0, 10, 0xFFFFFFFF, RNG.getrandbits(32)]), RNG.choice([3, 12, 131072, RNG.getrandbits(32)])))
    return out


def test_reference_is_the_replaced_word_definitions():
    from op_circuits.registry import stop_check as SC
    from op_circuits.registry import stop_rule as X

    for case in _cases(6, 2):
        assert R.stop_rule(*case) == X.reference(*case)
        assert R.stop_packed(*case) == X.reference16(*case)
    for T, stops, mt, pl, ml, fin in [(4, (2, 7), 16, 3, 64, 1), (3, (), 3, 0, 100, 2), (5, (9,), 100, 60, 64, 3)]:
        for _ in range(32):
            ids = [RNG.choice([2, 7, 9, 1]) for _ in range(T)]
            assert R.stop_check(ids, stops, mt, pl, ml, fin) == SC.reference(ids, stops, mt, pl, ml, fin)


@pytest.mark.parametrize("output", S.OUTPUTS)
def test_gates_are_the_reference(output):
    T, K = 5, 2
    cases = _cases(T, K, 128)
    cols = [np.array([c[i] for c in cases], dtype=np.uint64) for i in range(5)]
    got = evaluate_words(bind(S.StoppingRule, length=T, stop_count=K, output=output), *cols)
    ref = R.stop_rule if output == "pair" else R.stop_packed
    want = np.array([ref(*c) for c in cases], dtype=np.uint64)
    assert np.array_equal(np.asarray(got).reshape(len(cases), -1), want.reshape(len(cases), -1))


@pytest.mark.parametrize("old,statics", [
    ("StopRule_v2{T=5,NSTOP=2}", dict(length=5, stop_count=2, output="pair")),
    ("StopRule16_v2{T=5,NSTOP=2}", dict(length=5, stop_count=2, output="packed")),
])
def test_lowering_is_the_replaced_definitions(old, statics):
    pin = json.loads((OLD / "boolean_stop_rule.circuit-check.json").read_text())["definitions"][old]
    got = L.lower(bind(S.StoppingRule, **statics))
    assert (got.ands, got.type) == (pin["and"], pin["type"])
