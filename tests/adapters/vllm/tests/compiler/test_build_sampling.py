"""`compiler.build_sampling`: a sampled request states its seed and its temperature, or its policy is refused by name."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from verity_vllm.compiler.build_sampling import sampler_geometry, sampling_policy


def _policy(tmp_path, requests: list[dict], variants: dict | None = None) -> dict:
    path = tmp_path / "workload.json"
    path.write_text(json.dumps({"requests": requests, **({"variants": variants} if variants else {})}))
    return sampling_policy(None, str(path))


def test_greedy_needs_no_seed(tmp_path):
    assert _policy(tmp_path, [{"request_id": "a"}])["kind"] == "greedy"


@pytest.mark.parametrize("request_, missing", [({"request_id": "a", "variant": "s"}, ["seed"]),
                                               ({"request_id": "a", "seed": 3}, ["temperature"])])
def test_a_sampled_request_without_its_seed_or_temperature_is_refused(tmp_path, request_, missing):
    pol = _policy(tmp_path, [request_], {"s": {"temperature": 0.7, "top_p": 0.95}})
    refusal = sampler_geometry(pol, SimpleNamespace(num_sms=132))
    assert refusal is not None and refusal["reason"] == "sampler" and refusal["detail"]["missing"] == missing


def test_a_stated_seed_and_temperature_pass_to_the_geometry(tmp_path):
    pol = _policy(tmp_path, [{"request_id": "a", "variant": "s", "seed": 3}], {"s": {"temperature": 0.7, "top_p": 0.95}})
    assert pol["seeded"] is True and pol["temperature"] == 0.7
    assert sampler_geometry(pol, SimpleNamespace(num_sms=132)) is None and pol["splits"] >= 1
