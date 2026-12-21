"""Offline wire evidence and scheduling must stay compatible with actual serving."""
import json
from dataclasses import replace

import pytest

from benchmarks.serving.protocol import Window
from benchmarks.serving.traffic import Traffic, workloads


def test_rehearsal_groups_engines_and_keeps_repeat_namespaces():
    listed = workloads("3x4x2,1x8x2/8,3x4x2")
    traffic = Traffic(model="host-local", vocabulary=128, response_mode="stream", prefix_policy="isolated")
    rows = traffic.preview(listed, None, warmup=True)
    assert [(r["engine"], r["repeat"]) for r in rows] == [(0, 0), (0, 1), (1, 0)]
    assert rows == replace(traffic, model="other").preview(listed, None, warmup=True)
    assert rows[0]["requests_before_isolation_sha256"] == rows[1]["requests_before_isolation_sha256"]
    assert len({r[k] for r in rows for k in ("warmup_sha256", "requests_sha256")}) == 6
    assert all(k not in json.dumps(rows) for k in ("host-local", '"prompt"', "cache_salt"))
    bodies, offsets, evidence = traffic.prepare(listed[0], 1, warmup=False)
    assert all(b["return_token_ids"] and b["stream"] and b["stream_options"]["include_usage"] for b in bodies)
    assert offsets is None and evidence.items() <= rows[1].items()


def test_pacing_changes_arrivals_without_changing_content():
    listed = workloads("8x8x2,8x8x2", "1,2")
    traffic = Traffic(model="", vocabulary=100, response_mode="stream")
    a, b = traffic.preview(listed, None, warmup=False)
    assert "warmup_sha256" not in a
    assert a["bodies_sha256"] == b["bodies_sha256"] and a["requests_sha256"] != b["requests_sha256"]
    assert a["last_arrival_s"] == 2 * b["last_arrival_s"]
    with pytest.raises(ValueError, match="arrivals"):
        traffic.preview(listed, Window(0, a["last_arrival_s"] + 1), warmup=False)


@pytest.mark.parametrize("spec", ["4x8-3x1", "4x8x3-1"])
def test_bad_ranges_fail_when_planning(spec):
    with pytest.raises(ValueError, match="LO-HI"):
        workloads(spec)


@pytest.mark.parametrize("change, reason", [
    ("none", None), ("other", None), ("first", "stock-load-2-1"),
    ("missing", "invalid-stock-input"), ("different", "invalid-stock-input"),
    ("unstable", "stock-drift-1"),
])
def test_stock_first_request_alone_and_under_load(change, reason):
    from benchmarks.serving.client import summary
    from benchmarks.serving.comparison import stock_stability

    listed = workloads("8x256x1,1x256x1,1x256x1,8x256x1")
    traffic = Traffic(model="m", vocabulary=154880, prefix_policy="isolated")
    rows = traffic.preview(listed, None, warmup=True)
    for w, row in zip(listed, rows, strict=True):
        n = row["requests"]
        row.update(workload=w._asdict(), warmup_s=1, served=summary([(1, 1)] * n, 1),
                   outputs=["tokens:" + "a" * 64] * n)
        row["pass"] = True
        if n > 1:
            if change == "missing":
                del row["first_request_sha256"]
            if change == "different":
                row["first_request_sha256"] = "c" * 64
            if change in ("first", "other") or (change == "unstable" and row["repeat"]):
                row["outputs"][int(change == "other")] = "tokens:" + "b" * 64
    doc = dict(arm="plain", workloads=rows, launch=dict(arguments={"seed": 0}, environment={}),
               provenance=dict(warmup=True, engine={"seed": 0}, stock_scheduler="default", prefix_policy="isolated",
                               workload_plan=[[w.name for w in listed]]))
    assert stock_stability(doc, listed, prefix_policy="isolated", scheduler="default") == reason


@pytest.mark.parametrize("unstable, reason", [
    (set(), "stock-load-1-2-load-3-4"),
    ({1}, "stock-drift-1-load-3-4"),
    ({2}, "stock-drift-2-load-3-4"),
    ({3, 4}, "stock-drift-3-4-load-1-2"),
    ({2, 3}, "stock-drift-2-3"),
])
def test_stock_load_checks_independent_stable_pairs(unstable, reason):
    from benchmarks.serving.client import summary
    from benchmarks.serving.comparison import stock_stability

    listed = workloads("1x16x1,8x16x1,1x32x1,8x32x1,8x32x1,1x32x1,8x16x1,1x16x1")
    traffic = Traffic(model="m", vocabulary=154880, prefix_policy="isolated")
    rows = traffic.preview(listed, None, warmup=True)
    for index, (w, row) in enumerate(zip(listed, rows, strict=True)):
        n = row["requests"]
        token = "a" if n == 1 else "b"
        if row["repeat"] and len(rows) - index in unstable:
            token = "c"
        row.update(workload=w._asdict(), warmup_s=1, served=summary([(1, 1)] * n, 1),
                   outputs=["tokens:" + token * 64] * n)
        row["pass"] = True
    doc = dict(arm="plain", workloads=rows, launch=dict(arguments={"seed": 0}, environment={}),
               provenance=dict(warmup=True, engine={"seed": 0}, stock_scheduler="default", prefix_policy="isolated",
                               workload_plan=[[w.name for w in listed]]))
    assert stock_stability(doc, listed, prefix_policy="isolated", scheduler="default") == reason
    rows[-1]["first_request_sha256"] = "f" * 64
    assert stock_stability(doc, listed, prefix_policy="isolated", scheduler="default") == "invalid-stock-input"


def test_client_limit_preserves_request_set_and_schedule():
    from benchmarks.serving.traffic import limit_concurrency

    original = "8x256x32,4x8x2@1/8,1x4x2"
    assert limit_concurrency(original, None) == original
    limited = limit_concurrency(original, 2)
    assert limited == "8x256x32@2/256,4x8x2@1/8,1x4x2@1/256"
    assert limit_concurrency(limited, 2) == limited
    traffic = Traffic(model="m", vocabulary=154880, response_mode="stream", rate=1.5)
    for a, b in zip(workloads(original), workloads(limited), strict=True):
        for warmup in (False, True):
            assert traffic.prepare(a, 0, warmup=warmup) == traffic.prepare(b, 0, warmup=warmup)
    with pytest.raises(ValueError, match="positive"):
        limit_concurrency(original, 0)
