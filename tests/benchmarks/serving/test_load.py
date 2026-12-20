"""One load can meet limits, miss them or lack sufficient evidence for attribution."""

import pytest

from benchmarks.serving.client import Sample, window_metrics
from benchmarks.serving.load import Limits, assess
from benchmarks.serving.protocol import Window
from benchmarks.serving.streaming import Timing

LIMITS = Limits(ttft_s=.2, tpot_s=.05, dispatch_s=.01)


def trial(**changes):
    values = dict(window_arrivals=100, window_dispatched=100, window_completed=100,
                  window_waiting_start=0, window_waiting_end=0, window_outstanding_start=4,
                  window_outstanding_end=4, window_tokens_per_s=1000, window_dispatch_lag_max_s=.001,
                  window_ttft_p95_s=.18, window_tpot_p95_s=.03, window_tpot_requests=100)
    return {"served": values | changes}


def test_limits_require_repeats_and_distinguish_client_backpressure() -> None:
    stable = [trial(), trial()]
    assert assess(stable, LIMITS)["status"] == "inconclusive"
    assert assess(stable + [trial(window_tokens_per_s=800)], LIMITS)["median_tokens_per_s"] == 1000
    late = trial(window_ttft_p95_s=.25)
    assert assess(stable + [late], LIMITS)["status"] == "missed"
    for change in (dict(window_dispatch_lag_max_s=.4), dict(window_outstanding_end=6),
                   dict(window_waiting_end=1), dict(window_tpot_requests=0), dict(window_completed=0)):
        result = assess(stable + [trial(**change)], LIMITS)
        assert result["status"] == "inconclusive" and "median_tokens_per_s" not in result


@pytest.mark.parametrize("bad", [0, -1, float("inf"), float("nan"), True, "1"])
def test_invalid_limits_fail_closed(bad):
    with pytest.raises(ValueError):
        Limits(ttft_s=bad, tpot_s=.01, dispatch_s=.01)


def test_queue_occupancy_integrates_partial_requests_and_ties():
    def sample(due, sent, end):
        timing = Timing(sent, end, end - sent, 2, int(1 <= sent < 3) + int(1 <= end < 3))
        return Sample(sent, end, sent - due, {"usage": {"completion_tokens": 2}, "stream_timing": timing})

    samples = [sample(0, .5, 2), sample(.5, 2, 3), sample(1, 3, 4), sample(3, 4, 5)]
    w = window_metrics(samples, [0, .5, 1, 3], 0, Window(1, 3))
    assert w["window_waiting_start"] == w["window_waiting_end"] == 1
    assert w["window_dispatched"] == 1
    assert w["window_mean_waiting"] == 1.5
    assert w["window_mean_in_flight"] == 1


def test_limits_cli_rejects_missing_evidence_but_writes_diagnostics(tmp_path, monkeypatch):
    import json
    import sys

    from benchmarks.serving.report import main

    limits = tmp_path / "limits.json"
    out = tmp_path / "report.json"
    limits.write_text(json.dumps(vars(LIMITS)))
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--limits", str(limits), "--out", str(out)])
    assert main() == 1
    result = json.loads(out.read_text())
    assert result["offered_load"] == {"limits": vars(LIMITS), "workloads": {}}
    assert not result["replay_coverage"]["complete"]


def test_delayed_arrival_from_before_window_cannot_qualify():
    def sample(due, sent, end):
        timing = Timing(sent, end, end - sent, 2, 2 if sent < 3 else 0)
        return Sample(sent, end, sent - due, {"usage": {"completion_tokens": 2}, "stream_timing": timing})

    samples = [sample(0, 1.25, 1.5), sample(1.5, 1.5, 1.54), sample(3, 3, 4)]
    w = window_metrics(samples, [0, 1.5, 3], 0, Window(1, 3))
    assert w["window_dispatch_lag_max_s"] == 0
    assert w["window_carry_dispatch_lag_max_s"] == 1.25
    for lag in (1.25, None, 0, float("nan")):
        result = assess([trial(**(w | {"window_carry_dispatch_lag_max_s": lag}))] * 3, LIMITS)
        assert result["status"] == "inconclusive"
        assert "opening queue" in result["issues"][0]


def test_in_flight_growth_blocks_pass_but_preserves_observed_miss():
    # One queued request moves into transport. Total outstanding is unchanged.
    values = dict(window_waiting_start=1, window_dispatched=101, window_carry_dispatch_lag_max_s=.001)
    assert assess([trial(**values)] * 3, LIMITS)["status"] == "inconclusive"
    values["window_ttft_p95_s"] = .25
    missed = assess([trial(**values)] * 3, LIMITS)
    assert missed["status"] == "missed" and len(missed["in_flight_growth"]) == 3
    values["window_dispatch_lag_max_s"] = .4
    assert assess([trial(**values)] * 3, LIMITS)["status"] == "inconclusive"


def test_pause_hidden_by_mean_decode_fails_only_the_opt_in_gap_budget():
    # A speculative burst of 10 IDs followed by one ID 200 ms later averages 20 ms/token.
    sample = Sample(1, 1.25, 0, {"usage": {"completion_tokens": 11},
                                 "stream_timing": Timing(1.01, 1.21, .2, 2, 11)})
    rows = [{"served": window_metrics([sample], [1], 0, Window(1, 2))}] * 3
    assert assess(rows, LIMITS)["status"] == "within limits"
    assert assess(rows, Limits(ttft_s=.2, tpot_s=.05, dispatch_s=.01, max_chunk_gap_s=.2))["status"] == "within limits"
    result = assess(rows, Limits(ttft_s=.2, tpot_s=.05, dispatch_s=.01, max_chunk_gap_s=.15))
    assert result["status"] == "missed"
    assert result["latency_misses"] == [f"trial {i} maximum chunk gap" for i in range(3)]


@pytest.mark.parametrize("metric", ["window_ttft_p95_s", "window_tpot_p95_s", "window_max_chunk_gap_s"])
@pytest.mark.parametrize("bad", [None, -1, True, float("inf"), float("nan"), "0"])
def test_missing_or_invalid_latency_cannot_pass(metric, bad):
    limits = Limits(ttft_s=.2, tpot_s=.05, dispatch_s=.01, max_chunk_gap_s=.15)
    row = trial(window_max_chunk_gap_s=0)
    if bad is None:
        del row["served"][metric]
    else:
        row["served"][metric] = bad
    assert assess([row] * 3, limits)["status"] == "inconclusive"
