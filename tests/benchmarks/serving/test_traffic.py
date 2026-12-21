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
