"""Fixed-clock delivery and scheduled-arrival latency have different populations."""
import pytest

from benchmarks.serving import client, streaming
from benchmarks.serving.benchmark import Unmatched
from benchmarks.serving.protocol import ServingTrial, Window, measurement_window
from benchmarks.serving.comparison import window_cost


def test_arrivals_after_window_and_tokens_at_end_are_excluded() -> None:
    window = Window(1, 3)
    arrivals = [0, 1, 2, 3]

    def response(sent, end, *at):
        lines = [b'data: {"choices":[{"index":0,"token_ids":[3]}]}'] * 2
        lines += [b'data: {"choices":[{"index":0,"token_ids":[],"finish_reason":"length"}]}',
                  b'data: {"choices":[],"usage":{"completion_tokens":2}}', b"data: [DONE]"]
        got = streaming.completion(lines, iter(at).__next__, window=window.shifted(10))
        return client.Sample(sent, end, 0, got)

    samples = [response(10, 12, 10.5, 11), response(11, 13, 11.5, 12), response(12, 20, 13, 19),
               response(13, 25, 20, 24)]
    result = client.window_metrics(samples, arrivals, 10, window)
    assert result["window_tokens"] == 3 and result["window_tokens_per_s"] == 1.5
    assert result["window_arrivals"] == 2 and result["window_completed"] == 1
    assert result["window_outstanding_start"] == 1 and result["window_outstanding_end"] == 2
    assert result["window_cohort_tokens"] == 4
    assert result["window_tpot_p95_s"] == pytest.approx(5.725)
    row = dict(result, requests=4, output_tokens=8, wall_s=15, last_arrival_s=3)
    assert window_cost(row, row, window)["window_delivery_ratio"] == 1
    for edit in ({"window_outstanding_end": 1}, {"window_tokens": 4}, {"window_arrivals": None},
                 {"window_cohort_tokens": 5}, {"window_dispatched": 99}, {"last_arrival_s": 2}):
        with pytest.raises(Unmatched):
            window_cost(row, row | edit, window)


@pytest.mark.parametrize("text", ["1:1", "2:1", "-1:1", "0:inf", "nan:2", "0", "0:1:2"])
def test_invalid_window_rejected(text):
    with pytest.raises(ValueError):
        measurement_window(text, 1, "stream")


def test_window_requires_an_arrival_cohort_and_continued_traffic(tmp_path):
    for rate, mode in [(0, "stream"), (10, "full")]:
        with pytest.raises(ValueError):
            ServingTrial(configuration="toy", checkpoint=tmp_path, workloads="1x1x1",
                         window="1:2", rate=rate, response_mode=mode)
    window = Window(1, 2)
    for times in ([], [0, 1.5], [0, 2.1]):
        with pytest.raises(ValueError):
            window.check_arrivals(times)
