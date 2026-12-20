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
