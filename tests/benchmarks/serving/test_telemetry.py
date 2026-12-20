"""Optional server observations keep distinct clocks, denominators and coverage."""
import json

import pytest

from benchmarks.serving import client, streaming
from benchmarks.serving.protocol import Window
from benchmarks.serving.telemetry import differences, server_metrics


def reply(prompt, cached, queue_ms, drafts, accepted):
    return {"choices": [{"index": 0, "token_ids": [7, 8], "finish_reason": "length"}],
            "usage": {"completion_tokens": 2, "prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}},
            "metrics": {"queue_time_ms": queue_ms, "time_to_first_token_ms": 100,
                        "speculative_decoding": {"num_draft_tokens": drafts, "num_accepted_draft_tokens": accepted}}}


def test_full_and_stream_agree_and_aggregate_by_tokens():
    rows = [reply(10, 0, 20, 1, 1), reply(90, 80, 40, 4, 1)]

    class Server:
        def post(self, body):
            row = rows[body["index"]]
            if not body["stream"]:
                return row
            events = [{"choices": row["choices"]}, row | {"choices": []}]
            return streaming.completion([b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"])

    def drive(stream):
        return client.drive(Server(), [{"index": i, "stream": stream} for i in range(2)], 1)

    full, ids = drive(False)
    streamed, other = drive(True)
    assert ids == other
    assert all(full[k] == streamed[k] for k in full if k.startswith("server_"))
    assert full["server_queue_p95_s"] == pytest.approx(.039)
    assert full["server_scheduled_to_first_token_p95_s"] == .1
    assert full["server_cached_fraction"] == .8
    assert full["server_draft_acceptance"] == .4


def test_incomplete_signals_do_not_silently_count_as_zero():
    a = reply(10, 0, 0, 0, 0)
    complete = dict(requests=2, **server_metrics([a, a]))
    assert complete["server_cached_fraction"] == 0
    assert "server_draft_acceptance" not in complete
    partial = dict(requests=2, **server_metrics([a, {"usage": {}, "metrics": None}]))
    assert partial["server_cache_requests"] == partial["server_queue_requests"] == 1
    assert "server_cached_fraction" not in partial and "server_queue_p95_s" not in partial
    assert not differences(complete, partial)


def test_window_observes_scheduled_arrivals_and_keeps_engine_and_client_wait_distinct():
    def sample(start, cached):
        response = reply(100, cached, 50, 2, 1)
        response["stream_timing"] = streaming.Timing(start, start, 0, 1, 0)
        return client.Sample(start, start + 1, .25, response)

    measurements = client.window_metrics([sample(.25, 50), sample(1.25, 0)], [0, 1], 0, Window(1, 2))
    assert measurements["window_server_cache_requests"] == 1
    assert measurements["window_server_cached_tokens"] == 0
    assert measurements["window_server_queue_p95_s"] == .05
    assert measurements["window_dispatch_lag_max_s"] == .25


def test_differences_require_equal_prompt_populations():
    base = dict(requests=1, **server_metrics([reply(100, 80, 10, 4, 2)]))
    arm = dict(requests=1, **server_metrics([reply(100, 60, 20, 3, 1)]))
    delta = differences(base, arm)
    assert delta["server_cached_fraction_delta"] == pytest.approx(-.2)
    assert delta["server_queue_p95_delta_s"] == .01
    assert delta["server_draft_acceptance_delta"] == pytest.approx(-1/6)
    with pytest.raises(ValueError, match="prompt token counts"):
        differences(base, arm | {"server_prompt_tokens": 101})


@pytest.mark.parametrize("row", [reply(1, 2, 1, 1, 1), reply(1, False, 1, 1, 1), reply(1, 1, -1, 1, 1),
                                 reply(1, 1, float("nan"), 1, 1), reply(1, 1, 1, 1, 2)])
def test_bad_telemetry_rejected(row):
    with pytest.raises(ValueError):
        server_metrics([row])
