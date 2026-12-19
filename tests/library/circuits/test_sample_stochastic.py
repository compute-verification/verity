"""`Sample_v1`: the Gumbel select's gates against the reference, the nucleus plan's wiring, and the launch rule."""
from __future__ import annotations

import numpy as np
import pytest
from verity.circuits.defs import bind
from verity.circuits.evaluation.bits import evaluate_words

from operations.sample import nucleus as N
from operations.sample import stochastic as S
from operations.sample import stochastic_reference as R


@pytest.mark.slow
def test_gumbel_gates_are_the_reference():
    """Three lanes' Philox rounds and logarithms, about 8 s; no cheaper check states the select's tie and NaN order."""
    rows = np.random.default_rng(3).normal(size=(3, 3)).astype(np.float32).view(np.uint32).astype(np.uint64)
    rows[0, 2] = rows[2, 0] = 0x7FC00000
    operands = [(1, 2, 0x3F800000), (2 ** 63, 3, 0x80000000), (5, 9, 0x3F000000)]
    got = evaluate_words(bind(S.Sample, width=3, noise="gumbel", temperature="none", nucleus="none"), rows,
                         *(np.array(column, np.uint64) for column in zip(*operands)))
    assert np.asarray(got).reshape(-1).tolist() == [R.gumbel(row, *o) for row, o in zip(rows, operands)]


@pytest.mark.parametrize("width", [5, 70])
def test_nucleus_plan_wires_each_port_to_an_output_of_its_type(width):
    row = {"logits", "top_p", "seed", "position", "temperature", "splits"}
    outputs: dict = {}
    for u in N.plan(width):
        params, ret = u.definition.signature()
        wired = {port: outputs[key][i] for port, key, i in u.wires}
        assert {n for n, _ in params} == set(wired) | ({n for n, _ in params} & row)
        assert all(wired[n] == t for n, t in params if n in wired)
        assert (dict(params).get("logits") or dict(params)["probabilities"]).n == u.lanes[1] - u.lanes[0]
        outputs[u.key] = ret.fields if hasattr(ret, "fields") else (ret,)
    assert u.key[0] == "select" and u.lanes[1] == width and ret == bind(S.Sample, **S.launch(width, "triton", top_p=True)).signature()[1]


def test_launch_binds_the_statics():
    assert S.launch(151936, "triton") == dict(width=151936, noise="gumbel", temperature="none", nucleus="none")
    assert S.launch(64, "triton", top_p=True) == dict(width=64, noise="gumbel", temperature="divided", nucleus="split")
