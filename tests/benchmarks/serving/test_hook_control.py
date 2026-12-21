"""Fixed-order hook measurements obey the same traffic rules as separate engines."""
import pytest

from benchmarks.serving.client import summary
from benchmarks.serving.hook_control import diagnostic


def trial(index):
    served = summary([(1, 2)], 2)
    served.update(last_arrival_s=0, dispatch_lag_p90_s=.01, dispatch_lag_max_s=.01, http_p90_s=.99,
                  tpot_requests=1, ttft_p95_s=.2, tpot_p95_s=.1)
    return {"name": "w", "repeat": index % 2, "pass": True, "served": served, "outputs": ["tokens:" + "a" * 64],
            "requests_sha256": str(index) * 64, "warmup_sha256": str(index + 4) * 64,
            "requests_before_isolation_sha256": "a" * 64, "warmup_before_isolation_sha256": "b" * 64,
            "recorded_requests": [0]}


def measure(rows, rate=1):
    provenance = {"response_mode": "stream", "traffic": {"rate": rate}}
    return diagnostic(rows[:2], rows[2:], provenance)["w"]


def test_paced_hook_control_keeps_delivery_and_latency_separate():
    rows = [trial(i) for i in range(4)]
    rows[1]["served"]["tpot_p95_s"] = 0
    rows[2]["served"]["ttft_p95_s"] = .4
    result = measure(rows)
    assert result["median"]["delivered_throughput_ratio"] == 1
    assert result["median"]["ttft_p95_ratio"] == 1.5
    assert result["median"]["tpot_p95_delta_s"] == pytest.approx(.05)
    assert "tpot_p95_ratio" in result["pairs"][0]
    assert "tpot_p95_ratio" not in result["median"]
    for sample in result["pairs"]:
        assert "extra_percent" not in sample and "throughput_ratio" not in sample
    assert "issues" in measure(rows, rate=None)


@pytest.mark.parametrize("change", [{"last_arrival_s": .5}, {"dispatch_lag_max_s": None},
                                    {"ttft_p95_s": -1}, {"tokens_per_s": 100}])
def test_one_invalid_trial_excludes_hook_estimate(change):
    rows = [trial(i) for i in range(4)]
    rows[-1]["served"].update(change)
    assert set(measure(rows)) == {"issues"}
