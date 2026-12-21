"""A client fan-out, prefill or padded launch cannot establish concurrent draft verification."""
from __future__ import annotations

import hashlib

import pytest

from benchmarks.serving.batching import coverage
from benchmarks.serving.traffic import workloads
from verity_vllm import advice as A


def test_graph_padding_counts_launch_positions_once_per_step():
    from benchmarks.serving.batching import padding

    sizes = [(1, 1), (48, 48), (18, 24), (12, 12), (18, 24), (17, 24)]
    assert padding(iter(sizes)) == {
        "steps": 6, "scheduled": 114, "launched": 133, "extra": 19,
        "padded": [{"scheduled": 17, "launched": 24, "steps": 1},
                   {"scheduled": 18, "launched": 24, "steps": 2}]}
    assert padding(iter([(18, 18)]))["padded"] == []


def measured(tmp_path, groups):
    w, = workloads("2x16x20/2")
    records = [A.Arrive(request=r, before_step=0, prompt_tokens=16,
                        sampling=A.Sampling.GREEDY, seed=None) for r in (1, 2)]
    for step, ids in enumerate(groups):
        if step % 2 == 0:
            records.append(A.Boundary(boundary=step // 2, before_step=step))
        spans = tuple(A.Span(request=r, start=16, length=6) for r in ids)
        records.append(A.Step(step=step, spans=spans, accepted=dict.fromkeys(ids, 0), cached={},
                              preempted=(), launch_tokens=32))
    records.append(A.Close(before_step=len(groups)))
    data = b"".join(map(A.write, records))
    (tmp_path / "advice").write_bytes(data)
    return dict(name=w.name, recorded_requests=[2, 1], served={"requests": 2},
                advice_sha256=hashlib.sha256(data).hexdigest()), w


def test_decode_counts_measured_requests_in_distinct_blocks(tmp_path):
    args = measured(tmp_path, [[0, 1], [1, 2], [2, 1], [2]])
    result = coverage(tmp_path, *args)
    assert result["verification_steps_by_width"] == {1: 2, 2: 2}
    assert result["peak"] == result["blocks_at_target"] == 2
    for groups, blocks in [([[1, 2], [1, 2], [0, 2]], 1), ([[1], [2], [1]], 0)]:
        assert coverage(tmp_path, *measured(tmp_path, groups))["blocks_at_target"] == blocks


def test_decode_refuses_duplicate_spans_and_unbound_advice(tmp_path):
    with pytest.raises(ValueError, match="verification"):
        coverage(tmp_path, *measured(tmp_path, [[1, 1]]))
    row, w = measured(tmp_path, [[1, 2]])
    with pytest.raises(ValueError, match="mismatched"):
        coverage(tmp_path, {**row, "advice_sha256": "0" * 64}, w)


def test_placeholder_drafts_do_not_count_toward_verification_width(tmp_path):
    from dataclasses import replace

    row, workload = measured(tmp_path, [[1, 2], [1, 2], [1, 2]])
    path = tmp_path / "advice"
    records = [A.parse(line) for line in path.read_bytes().splitlines(keepends=True)]
    data = b"".join(A.write(replace(r, cached={1: 16}) if isinstance(r, A.Step) and r.step == 2 else r)
                    for r in records)
    path.write_bytes(data)
    result = coverage(tmp_path, {**row, "advice_sha256": hashlib.sha256(data).hexdigest()}, workload)
    assert result["verification_steps_by_width"] == {1: 1, 2: 2}
    assert result["blocks_at_target"] == 1


def turnover(tmp_path, *, early=False, waves=False, abort=False, padded=False, same_block=False):
    w, = workloads("4x16x20@2/4" if same_block else "4x16x20@2/2")
    records = []

    def arrive(step, *ids):
        for r in ids:
            records.append(A.Arrive(request=r, before_step=step, prompt_tokens=16,
                                    sampling=A.Sampling.GREEDY, seed=None))

    def verify(step, *ids):
        if step % w.every_steps == 0:
            records.append(A.Boundary(boundary=step // w.every_steps, before_step=step))
        spans = tuple(A.Span(request=r, start=16 + step, length=6) for r in ids)
        cached = {3: 16 + step} if padded and 3 in ids else {}
        records.append(A.Step(step=step, spans=spans, accepted=dict.fromkeys(ids, 0),
                              cached=cached, preempted=(), launch_tokens=12))

    arrive(0, 1, 2)
    verify(0, 1, 2)
    if early:
        arrive(1, 3)
    verify(1, 2, 1)
    records.append(A.Finish(request=1, after_step=1, reason="abort" if abort else "length"))
    if waves:
        records.append(A.Finish(request=2, after_step=1, reason="length"))
    if not early:
        arrive(2, 3)
    arrive(2, 4)
    verify(2, 4 if waves else 2, 3)
    verify(3, 3, 4 if waves else 2)
    records.append(A.Close(before_step=4))
    data = b"".join(map(A.write, records))
    (tmp_path / "advice").write_bytes(data)
    row = dict(name=w.name, recorded_requests=[3, 1, 4, 2], served={"requests": 4},
               advice_sha256=hashlib.sha256(data).hexdigest())
    return coverage(tmp_path, row, w)


def test_turnover_needs_a_new_arrival_and_a_continuing_request(tmp_path):
    result = turnover(tmp_path)
    assert result["blocks_at_target"] == 2
    assert result["replacement_requests"] == 1
    for case in ("early", "waves", "abort", "padded", "same_block"):
        row = turnover(tmp_path, **{case: True})
        if case in ("early", "waves", "abort"):
            assert row["blocks_at_target"] == 2
        assert row["replacement_requests"] == 0, case


def test_a_finished_request_cannot_count_as_continuing(tmp_path):
    row, w = measured(tmp_path, [[1, 2], [1, 2], [2, 1]])
    path = tmp_path / "advice"
    lines = path.read_bytes().splitlines(keepends=True)
    lines.insert(-2, A.write(A.Finish(request=1, after_step=1, reason="length")))
    data = b"".join(lines)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="lifetime"):
        coverage(tmp_path, {**row, "advice_sha256": hashlib.sha256(data).hexdigest()}, w)
