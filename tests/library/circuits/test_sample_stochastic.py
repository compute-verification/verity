"""`Sample_v1` and `Softmax_v1`: the reference against the replaced word Definitions and twin, and the lowering of the
pieces against the replaced Boolean Definitions' pinned digests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch

from operations.sample import stochastic as S
from operations.sample import stochastic_reference as R
from tests.library.circuits import lowering_compare as L
from tests.library.circuits import torch_sampler_twins as TW

OLD = Path(__file__).parents[3] / "library/circuits/op_circuits/registry"
RNG = np.random.default_rng(3)


def _pin(module: str, key: str) -> dict:
    return json.loads((OLD / f"{module}.circuit-check.json").read_text())["definitions"][key]


@pytest.mark.slow
def test_gumbel_reference_is_the_replaced_word_definition():
    """The word Definition's evaluation compiles its scan of libdevice primitives, about 9 s; no cheaper oracle states the
    select's tie and NaN order."""
    from op_circuits.registry import sampling as SM

    V = 4
    rows = RNG.normal(size=(2, V)).astype(np.float32).view(np.uint32)
    rows[0, 2] = 0x7FC00000
    for row, (seed, pos, temp) in zip(rows, [(1, 2, 0x3F800000), (2 ** 63, 3, 0x80000000)]):
        got = R.gumbel(row, seed, pos, temp)
        want = evaluate_batch(bind(SM.GumbelSelectF32, V=V), [[*map(int, row)]], [seed], [pos], [temp])
        assert got == int(np.asarray(want).reshape(-1)[0])


def test_softmax_reference_is_the_replaced_twin():
    x = RNG.normal(scale=4, size=(2, 12256 + 4 * 37)).astype(np.float32).view(np.uint32)
    x[0, 5] = 0xFF800000
    assert np.array_equal(R.softmax(x), TW.softmax_rows(x))


@pytest.mark.parametrize("module,old,new", [
    ("gumbel_boolean", "GumbelSetup_v1{N=2}", bind(S.SampleSetup, offsets=2)),
    ("gumbel_boolean", "GumbelLaneHead_v1", bind(S.SampleLaneHead)),
    ("torch_sampler", "SoftmaxF32MaxStep_v1", bind(S.SoftmaxStep, fold="max")),
    ("torch_sampler", "SoftmaxF32LaneMax_v1{KL=2,T=3}", bind(S.SoftmaxLane, vectors=2, tail=3, fold="max")),
])
def test_lowering_is_the_replaced_definitions(module, old, new):
    got = L.lower(new)
    assert (got.ands, got.type) == (_pin(module, old)["and"], _pin(module, old)["type"])


def test_launch_binds_the_statics():
    assert S.launch(151936, "triton") == dict(width=151936, noise="gumbel", temperature="none", nucleus="none")
    assert S.launch(64, "triton", top_p=True)["nucleus"] == "split"


def _sigma(word):
    """σ of an old word form, its inner lane's σ registered once (the old temperature has no Boolean version)."""
    from verity.circuits.defs import REGISTRY
    from verity.circuits.ops.boolean import versions
    from verity.circuits.ops.boolean.versions import sigma_lift

    from op_circuits.registry import sampling as SM

    if REGISTRY.resolve("TemperatureLane_v2") is None:
        sigma_lift(SM.TemperatureLane, 2)
        versions._TABLE.clear()  # a lookup made before it cached the table without it
        versions._VERSIONS.clear()
    return sigma_lift(word, 2, register=False)


@pytest.mark.parametrize("greedy", ["computed", "given"])
def test_temperature_lowering_is_sigma_of_the_replaced_word_definitions(greedy):
    from op_circuits.registry import sampling as SM

    old = _sigma(SM.TemperatureScale if greedy == "computed" else SM.TemperatureScaleGivenGreedy)
    want, got = L.lower(bind(old, V=1)), L.lower(bind(S.SampleTemperature, width=1, greedy=greedy))
    assert (got.ands, got.type) == (want.ands, want.type)


def test_nucleus_lowering_is_the_replaced_definition():
    got = L.lower(bind(S.SampleNucleusHead, lanes=8, first=False))
    assert (got.ands, got.type) == (_pin("boolean_topp_stages", "TopPStatsHead_v2{N=8,FIRST=False}")["and"],
                                    _pin("boolean_topp_stages", "TopPStatsHead_v2{N=8,FIRST=False}")["type"])
