"""The one workload: the smallest definition's request at time 0, a rate's arrivals, the refusals, and the record
carrying the identity read."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pytest

from benchmarks import bench as B
from benchmarks import workload as W


def test_the_default_is_one_request_of_eight_tokens_and_two_outputs_at_once() -> None:
    w = W.workload(W.PARAMETERS)
    [(at, body)] = w.requests
    assert at == 0.0 and len(body["prompt"]) == 8 and body["max_tokens"] == 2 and "model" not in body
    assert w.identity.startswith("generated:token-requests/v1:seed=0:") and w.identity.endswith("|timed:at-once")
    assert w == W.workload(W.PARAMETERS)


def test_a_rate_generates_its_arrivals_from_its_seed() -> None:
    p = {**W.PARAMETERS, "timing": "rate", "rate": 4.0, "timing_seed": 3}
    w = W.workload(p)
    assert w == W.workload(p) and w.requests[0][0] > 0 and w.identity.endswith("|timed:rate,rate=4.0,seed=3")
    assert w.requests[0][0] != W.workload({**p, "timing_seed": 4}).requests[0][0]


@pytest.mark.parametrize(("change", "refusal"), [
    ({"dataset": "nope"}, "--dataset nope --split '': no input dataset 'nope'"),
    ({"split": "head"}, "--dataset glm53_requests_1_8_2 --split 'head': input dataset 'glm53_requests_1_8_2' has no split"),
    ({"timing": "burst"}, "--timing burst --rate 0.0: at-once, or rate with a positive --rate"),
    ({"timing": "rate"}, "--timing rate --rate 0.0: at-once, or rate with a positive --rate"),
])
def test_an_unknown_dataset_split_or_rule_is_refused_by_its_parameter(change: dict, refusal: str) -> None:
    with pytest.raises(B.Refused, match="^" + refusal.replace("(", r"\(")):
        W.workload({**W.PARAMETERS, **change})


def test_the_result_record_carries_the_identity_read(tmp_path: Path) -> None:
    def measure(configuration: str, p: Mapping[str, B.Parameter], out: Path) -> B.Measured:
        w = W.workload(p)
        return B.Measured({"n": [float(len(w.requests))]}, B.Guard(True, "sent"), {}, w.identity)
    b = B.Benchmark("q", (B.Number("n", "requests", "higher"),), "none", "sent", W.PARAMETERS, measure)
    r = B.run("fake", b, "c", {}, tmp_path)
    assert r.dataset == W.workload(W.PARAMETERS).identity
    assert B.Result.from_json((tmp_path / "result.json").read_text()) == r


def test_a_spelled_dataset_reads_as_the_definition_of_the_same_parameters() -> None:
    assert W.workload({**W.PARAMETERS, "dataset": "1x8x2"}, 154820, 0) == W.workload(W.PARAMETERS)
    assert len(W.workload({**W.PARAMETERS, "dataset": "3x5x7"}, 100, 1).requests) == 3
    with pytest.raises(B.Refused, match="no input dataset '1x8x2'"):
        W.workload({**W.PARAMETERS, "dataset": "1x8x2"})
    with pytest.raises(B.Refused, match="a spelled dataset has no split 'head'"):
        W.workload({**W.PARAMETERS, "dataset": "1x8x2", "split": "head"}, 100)


def test_a_spelled_range_gives_requests_of_mixed_sizes() -> None:
    mixed = [body for _, body in W.workload({**W.PARAMETERS, "dataset": "40x4-9x2-5"}, 100, 0).requests]
    assert {len(b["prompt"]) for b in mixed} == set(range(4, 10)) and {b["max_tokens"] for b in mixed} == set(range(2, 6))
    with pytest.raises(B.Refused, match="LO at most HI"):
        W.workload({**W.PARAMETERS, "dataset": "4x9-4x2"}, 100)
