"""`Philox_v1` and its pieces: the reference against the replaced twin and word Definitions, the elements' gates against the
reference, and the lowering against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import random as P
from operations.sample import random_reference as R
from tests.library.circuits import lowering_compare as L
from tests.library.circuits import torch_sampler_twins as TW

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(5)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.parametrize("distribution,old", [("uniform", TW.uniform_rows), ("exponential", TW.exponential_rows),
                                              ("uniform_double", TW.uniform_double_rows)])
def test_reference_is_the_replaced_twin(distribution, old):
    for seed, offset, n, sms, tps in [(7, 0, 1100, 1, 256), (2 ** 40 + 3, 12, 300, 4, 512), (0, 2 ** 33, 5000, 2, 1024)]:
        assert np.array_equal(R.philox_row(seed, offset, n, distribution, sms, tps), old(seed, offset, n, sms, tps))
        unroll = "uniform_double" if distribution == "uniform_double" else "uniform"
        want = (TW.offset_after_double if unroll == "uniform_double" else TW.offset_after)(offset, n, sms, tps)
        assert R.offset(offset, n, distribution, sms, tps) == want


def test_stream_reference_is_the_replaced_words():
    from op_circuits.registry import sampling as SM

    for seed, pos in [(0, 0), (12345, 7), (2 ** 63 + 5, 2 ** 40)]:
        key = R.stream_key(seed, pos)
        assert key == SM.stream_key(seed, pos)
        assert [R.lane(key, v) for v in range(8)] == [SM.noise_lane_gpu(key, v) for v in range(8)]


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


@pytest.mark.parametrize("old,new", [
    ("CurandPhiloxKeys_v1", bind(P.PhiloxKeys)),
    ("CurandCounters_v1{K=2}", bind(P.PhiloxCounters, calls=2)),
    ("CurandRand_v1", bind(P.PhiloxElement, distribution="uniform")),
    ("CurandUniformDouble_v1", bind(P.PhiloxElement, distribution="uniform_double")),
    ("CurandOffsetAfterDouble_v1{N=300,SMS=4,TPS=512}",
     bind(P.PhiloxOffset, count=300, distribution="uniform_double", multiprocessors=4, threads_per_multiprocessor=512)),
])
def test_lowering_is_the_replaced_definitions(old, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin("torch_sampler", old)["and"], _pin("torch_sampler", old)["type"])


def test_launch_binds_the_statics():
    assert P.statics(1100, "float32", "uniform", 132, 2048) == dict(
        count=1100, distribution="uniform", multiprocessors=132, threads_per_multiprocessor=2048)
    assert P.statics(9, "float64", "uniform", 1, 256)["distribution"] == "uniform_double"
