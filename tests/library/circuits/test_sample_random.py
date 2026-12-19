"""`Philox_v1` and its pieces: the reference's Philox against Random123's known answers, and the gates against the reference."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import random as P
from operations.sample import random_reference as R

RNG = np.random.default_rng(5)


@pytest.mark.parametrize("counter,key,want", [
    ((0, 0, 0, 0), (0, 0), "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
    ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, "408f276d 41c83b0e a20bc7c6 6d5451fd"),
    ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0), "d16cfe09 94fdcceb 5001e420 24126ea1"),
])
def test_reference_philox_is_random123s(counter, key, want):
    assert " ".join(f"{int(w):08x}" for w in R.philox(*counter, *key)) == want


def test_stream_is_the_reference():
    seeds, positions = np.array([0, 12345, 2 ** 63 + 5], np.uint64), np.array([0, 7, 2 ** 40], np.uint64)
    keys = np.asarray(evaluate_words(bind(P.PhiloxStreamKey), seeds, positions)).reshape(-1)
    assert keys.tolist() == [R.stream_key(int(s), int(p)) for s, p in zip(seeds, positions)]
    lanes = np.array([0, 5, 151935], np.uint64)
    noise = np.asarray(evaluate_words(bind(P.PhiloxLane, distribution="gumbel"), keys.astype(np.uint64), lanes)).reshape(-1)
    assert noise.tolist() == [R.lane(int(k), int(v)) for k, v in zip(keys, lanes)]


@pytest.mark.slow
@pytest.mark.parametrize("distribution", ["uniform", "uniform_double"])
def test_row_is_the_reference(distribution):
    """A row's threads, calls and components against the reference's order: about 8 s, and only a row wires them."""
    statics = dict(count=5, distribution=distribution, multiprocessors=1, threads_per_multiprocessor=256)
    cases = [(7, 0), (2 ** 40 + 3, 12)]
    got = evaluate_words(bind(P.Philox, **statics), *(np.array(c, np.uint64) for c in zip(*cases)))
    want = np.stack([R.philox_row(seed, offset, 5, distribution, 1, 256) for seed, offset in cases])
    assert np.array_equal(np.asarray(got).astype(np.uint64), want.astype(np.uint64))
    assert R.offset(12, 5, distribution, 1, 256) == 16


@pytest.mark.parametrize("distribution", ["uniform", "uniform_nonzero", "exponential"])
def test_elements_are_the_reference(distribution):
    w = np.concatenate([np.array([0, 1, 0xFFFFFFFF, 0xFFFFFF7F, 0x80000000], np.uint64),
                        RNG.integers(0, 1 << 32, 251, dtype=np.uint64)])
    got = np.asarray(evaluate_words(bind(P.PhiloxElement, distribution=distribution), w)).reshape(-1)
    ref = {"uniform": R.uniform, "uniform_nonzero": R.uniform_nonzero, "exponential": R.exponential}[distribution]
    assert np.array_equal(got.astype(np.uint32), ref(w.astype(np.uint32)))


def test_double_element_is_the_reference():
    x, y = RNG.integers(0, 1 << 32, 256, dtype=np.uint64), RNG.integers(0, 1 << 32, 256, dtype=np.uint64)
    x[0], y[0] = 0xFFFFFFFF, 0xFFFFFFFF
    got = np.asarray(evaluate_words(bind(P.PhiloxElement, distribution="uniform_double"), x, y)).reshape(-1)
    assert np.array_equal(got.astype(np.uint64), R.uniform_double(x, y))


def test_launch_binds_the_statics():
    assert P.statics(1100, "float32", "uniform", 132, 2048) == dict(
        count=1100, distribution="uniform", multiprocessors=132, threads_per_multiprocessor=2048)
    assert P.statics(9, "float64", "uniform", 1, 256)["distribution"] == "uniform_double"
