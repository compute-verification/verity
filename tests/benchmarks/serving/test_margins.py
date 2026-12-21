"""Only the untimed probe requests log probabilities."""
import json

import pytest

from benchmarks.serving import margins
from benchmarks.serving.emissions import token_digest
from benchmarks.serving.traffic import Traffic, workloads


def response(token=7, gap=.25):
    key = f"token_id:{token}"
    probs = {"tokens": [key], "token_logprobs": [-1.0],
             "top_logprobs": [{f"token_id:{10-token}": -1-gap, key: -1.0}]}
    return {"choices": [{"token_ids": [token], "logprobs": probs}], "usage": {"completion_tokens": 1}}


@pytest.mark.parametrize("bad", [
    {"tokens": ["text"]}, {"token_logprobs": [True]}, {"token_logprobs": [-2]},
    {"top_logprobs": [{"token_id:7": -1}]},
    {"top_logprobs": [{"token_id:7": -1, "token_id:3": float("nan")}]},
    {"top_logprobs": [{"token_id:7": -1, "token_id:3": -.1}]},
    {"top_logprobs": [{"token_id:7": -1, "token_id:3": -9999}]},
    {"top_logprobs": [{"token_id:7": -1, "decoded": -2}]},
])
def test_malformed_candidates_cannot_establish_a_margin(bad):
    data = response()
    data["choices"][0]["logprobs"].update(bad)
    with pytest.raises(ValueError):
        margins.choice(data)


@pytest.mark.parametrize("spec", ["1x8x1", "2x8x2,2x8x2", "1x2-8x1,1x2-8x1", "2x8x1,2x8x1/4"])
def test_margins_require_repeated_first_token_plan(spec):
    with pytest.raises(ValueError):
        margins.validate(workloads(spec), "isolated", 0)


def test_flips_and_disagreement_are_separate_and_untimed():
    group = workloads("1x8x1,1x8x1")
    traffic = Traffic(model="m", vocabulary=1000, response_mode="stream", prefix_policy="isolated")
    rows, salts = [], set()
    for i, w in enumerate(group):
        requests, _, evidence = traffic.prepare(w, i, warmup=False)
        rows.append({**evidence, "name": w.name, "pass": True, "repeat": i, "outputs": [token_digest([[7]])]})
        salts.add(requests[0]["cache_salt"])
    replies = iter([response(7, 0), response(3, .125)])

    class Server:
        def post(self, body):
            assert body["logprobs"] == 2 and body["return_tokens_as_token_ids"] is True
            assert body["cache_salt"] not in salts and "stream" not in body and "stream_options" not in body
            salts.add(body["cache_salt"])
            return next(replies)

    before = json.dumps(rows)
    assert margins.probe(Server(), traffic, group, rows) == {group[0].name: {
        "observations": 2, "different_from_timed": 1, "changes_from_first_probe": 1,
        "min_gap": 0, "max_gap": .125, "max_gap_in_changed_pairs": .125}}
    assert before == json.dumps(rows) and len(salts) == 4
    rows[0]["requests_sha256"] = "bad"
    with pytest.raises(ValueError, match="inputs"):
        margins.probe(Server(), traffic, group, rows)
