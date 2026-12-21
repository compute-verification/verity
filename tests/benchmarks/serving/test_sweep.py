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
            "replay_coverage": {"complete": True},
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
    assert "refinement" not in result
    assert refine(runs) == {"status": "resolve observations"}


def refine(points, target=.95):
    return summarize(points, target_rate_ratio=target)["workloads"]["w"]["refinement"]


def test_one_paired_rate_can_refine_both_arms():
    points = [point(100), point(110, "missed", "missed")]
    result = refine(points)
    assert result["status"] == "refine"
    assert result["next_rps"] == pytest.approx(11000 ** .5)
    assert result["target_rate_ratio"] == .95
    assert result["lower"] == pytest.approx(100 / 110)
    assert result["upper"] == pytest.approx(110 / 100)
    for middle in [point(105), point(105, "missed", "missed")]:
        narrowed = refine([*points, middle])
        assert narrowed["status"] == "range above target"
        assert "next_rps" not in narrowed


def test_refine_the_wider_relative_gap_and_stop_outside_the_target():
    points = [point(80), point(100, record="missed"), point(110, "missed", "missed")]
    assert refine(points)["next_rps"] == pytest.approx(8000 ** .5)
    result = refine([*points, point(93, record="missed")])
    assert result["status"] == "range below target"
    assert "next_rps" not in result
    assert result["upper"] == pytest.approx(.93)
    assert refine(points, 1)["status"] == "refine"


@pytest.mark.parametrize("target", [float("nan"), float("inf"), True, 0, -1])
def test_invalid_target_rate_ratio(target):
    with pytest.raises(ValueError, match="target"):
        refine([point(1), point(2, "missed", "missed")], target)


def test_no_recommendation_without_confirmed_observations():
    assert refine([point(1), point(2)]) == {"status": "resolve observations"}
    assert refine([point(1, record="missed"), point(2), point(3, "missed", "missed")]) == {
        "status": "resolve observations"}
    for coverage in (None, {}, {"complete": False}):
        with pytest.raises(ValueError, match="complete replay"):
            refine([point(1) | {"replay_coverage": coverage}, point(2, "missed", "missed")])
    with pytest.raises(ValueError, match="unknown load assessment"):
        refine([point(1), point(2, "unknown"), point(4, "missed", "missed")])


def test_numeric_limits_cannot_create_another_rate():
    adjacent = refine([point(1.), point(1.0000000000000002, "missed", "missed")], 1)
    assert adjacent["status"] == "no distinct midpoint" and "next_rps" not in adjacent
    with pytest.raises(ValueError, match="numeric range"):
        refine([point(1e-200), point(1e200, "missed", "missed")])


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


def shared_trial():
    from benchmarks.serving.traffic import Traffic, workloads

    rates = [1., 2., 2., 1., 1., 2.]
    listed = workloads(",".join(["8x4x2"] * len(rates)), ",".join(map(str, rates)))
    traffic = Traffic(model="toy", vocabulary=128, prefix_policy="isolated", response_mode="stream", timing_seed=7)
    rows = traffic.preview(listed, None, warmup=True)
    for row, w in zip(rows, listed, strict=True):
        row.update(workload=w._asdict(), outputs=["tokens:" + "c" * 64] * 8)
    return {"workloads": rows, "provenance": {"workload_plan": [[w.name for w in listed]], "engine": {"seed": 0},
            "traffic": {"rates": rates, "timing_seed": 7}, "prefix_policy": "isolated"}}


def test_one_warm_engine_per_arm_keeps_measured_loads_separate():
    doc = shared_trial()
    digest = series_digest(doc)
    assert digest
    result = point(1)
    result["series_sha256"] = dict.fromkeys(["plain", "record"], digest)
    result["provenance"]["plain"] = doc["provenance"]
    result["replay_coverage"] = {"complete": True}
    first, second = doc["provenance"]["workload_plan"][0][:2]
    checks = {first: point(1)["offered_load"]["workloads"]["w"],
              second: point(2, record="missed")["offered_load"]["workloads"]["w"]}
    result["offered_load"]["workloads"] = checks
    grid = summarize([result])["workloads"]["8x4x2@8/256"]
    assert [p["rate"] for p in grid["points"]] == [1, 2]
    assert grid["bounds"]["record"]["status"] == "bracketed"
    assert grid["bounds"]["plain"]["status"] == "no upper miss"
    checks[second] = point(2, "missed", "missed")["offered_load"]["workloads"]["w"]
    planned = summarize([result], target_rate_ratio=.95)["workloads"]["8x4x2@8/256"]
    assert planned["refinement"]["next_rps"] == pytest.approx(2 ** .5)
    with pytest.raises(ValueError, match="exactly one"):
        summarize([result, result])
    with pytest.raises(ValueError, match="complete replay"):
        summarize([result | {"replay_coverage": {"complete": False}}])
    with pytest.raises(ValueError, match="mismatched request series"):
        summarize([result | {"series_sha256": {"plain": digest, "record": "a" * 64}}])
    checks[second] = {"excluded": ["changed outputs"]}
    with pytest.raises(ValueError, match="excluded"):
        summarize([result])


@pytest.mark.parametrize("edit", [
    lambda r: r["workloads"][1].update(outputs=["tokens:" + "b" * 64] * 8),
    lambda r: r["workloads"][1].update(warmup_content_sha256="d" * 64),
    lambda r: r["workloads"][1].update(requests_content_sha256=None),
    lambda r: r["workloads"][1].update(requests_sha256=r["workloads"][0]["requests_sha256"]),
    lambda r: r["workloads"][1].update(dataset=r["workloads"][0]["dataset"]),
    lambda r: r["workloads"][1]["workload"].update(concurrency=1),
    lambda r: r["workloads"][1].update(engine=1),
    lambda r: r["provenance"]["traffic"]["rates"].reverse(),
    lambda r: r["provenance"].update(prefix_policy="shared"),
    lambda r: r["workloads"].pop(),
])
def test_shared_engine_loads_cannot_change_content_or_cache_contract(edit):
    doc = shared_trial()
    edit(doc)
    assert series_digest(doc) is None
