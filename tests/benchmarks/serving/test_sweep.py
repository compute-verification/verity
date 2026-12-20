"""A rate sweep varies the arrival clock and nothing else."""
import pytest

from benchmarks.serving.benchmark import request_hashes
from benchmarks.serving.report import series_digest
from benchmarks.serving.sweep import summarize


def series(rate, **edit):
    row = dict(name="w", dataset=f"test|timed:rate,rate={float(rate)},seed=7", bodies_sha256="a" * 64,
               warmup_bodies_sha256="b" * 64, outputs=["tokens:" + "c" * 64])
    return series_digest({"workloads": [row | edit], "provenance": {"traffic": {"rate": rate, "timing_seed": 7}}})


def test_body_identity_is_independent_of_the_clock():
    bodies = [{"prompt": [1]}, {"prompt": [2]}]
    first, content = request_hashes(bodies, [1, 2])
    second, same = request_hashes(bodies, [.5, 1])
    assert first != second and content == same == request_hashes(bodies, None)[0]
    assert content != request_hashes(bodies[::-1], [1, 2])[1]
    assert series(1) and series(1) == series(2)
    assert series(1) != series(2, warmup_bodies_sha256="d" * 64)
    assert series(1) != series(2, outputs=["tokens:" + "d" * 64])
    assert series(2, dataset="test|timed:rate,rate=1.0,seed=7") is None
    assert series(2, bodies_sha256=None) is None


def point(rate, plain="within limits", record="within limits"):
    launch = {"arguments": {"seed": 0}, "environment": {}}
    return {"provenance": {"plain": {"traffic": {"rate": rate, "timing_seed": 7}, "engine": {"seed": 0}}},
            "series_sha256": dict.fromkeys(["plain", "record"], series(rate)),
            "server_launches": {"plain": launch, "record": launch.copy()},
            "offered_load": {"limits": {"ttft_s": .3}, "workloads": {"w": {
                "plain": {"status": plain, "median_tokens_per_s": 10 * rate},
                "record": {"status": record, "median_tokens_per_s": 9 * rate}}}}}


def test_bounds_keep_client_bottlenecks_separate():
    runs = [point(4, "missed", "missed"), point(2, record="inconclusive"), point(3, record="missed"), point(1)]
    result = summarize(runs)["workloads"]["w"]
    assert [p["rate"] for p in result["points"]] == [1, 2, 3, 4]
    assert result["bounds"]["record"] == dict(status="bracketed", highest_pass_rps=1, first_miss_rps=3,
                                              median_tokens_per_s_at_highest_pass=9, inconclusive_rps=[2])
    assert result["bounds"]["plain"]["highest_pass_rps"] == 3


@pytest.mark.parametrize(("a", "b", "expected"), [("missed", "within limits", "nonmonotonic"),
                                                 ("inconclusive", "missed", "no pass"),
                                                 ("within limits", "inconclusive", "no upper miss")])
def test_unresolved_points(a, b, expected):
    result = summarize([point(1, a), point(2, b)])
    assert result["workloads"]["w"]["bounds"]["plain"]["status"] == expected


def test_common_experiment_required():
    for change in (
        lambda r: r["series_sha256"].update(record=None),
        lambda r: r["series_sha256"].update(plain="e" * 64, record="e" * 64),
        lambda r: r["provenance"]["plain"]["traffic"].update(timing_seed=99),
        lambda r: r["provenance"]["plain"].update(inventory={"devices": ["other"]}),
        lambda r: r["server_launches"]["record"].update(environment={"changed": "1"}),
        lambda r: r["offered_load"]["workloads"]["w"].update(excluded=["missing replay"]),
        lambda r: r["offered_load"]["limits"].update(ttft_s=.4),
    ):
        other = point(2)
        change(other)
        with pytest.raises(ValueError):
            summarize([point(1), other])
    with pytest.raises(ValueError, match="distinct"):
        summarize([point(1), point(1)])
