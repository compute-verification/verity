"""Analysis of published runs needs neither an engine nor a checkpoint."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.serving.artifacts import write_json
from benchmarks.serving.client import summary
from benchmarks.serving.report import report


def publish(root: Path, arm: str, seconds: float, **edit) -> None:
    provenance = {"workload_plan": [["w", "w"]], "commit": "a", "dirty": False, "configuration": "toy", "engine": {"seed": 0}, "seed": 0,
                  "warmup": True, "installed": {"vllm": "abc"}, "layers": 1, "config_sha512": "a" * 128,
                  "inventory": {"devices": ["toy"], "driver": "1"}, "checkpoint_source": {"seed": 12}}
    row = {"engine": 0, "repeat": 0, "requests_sha256": "a" * 64, "warmup_sha256": "b" * 64,
           "requests_before_isolation_sha256": "d" * 64, "warmup_before_isolation_sha256": "e" * 64,
           "pass": True, "name": "w", "dataset": "same", "workload": {"concurrency": 1},
           "served": summary([(seconds, 10)], seconds), "outputs": ["tokens:" + "a" * 64],
           "startup_s": 123, "warmup_s": 45, "close_s": 17}
    write_json(root / arm / f"{arm}.json", {"arm": arm, "provenance": provenance,
               "launch": {"arguments": {"seed": 0}, "environment": {}},
               "workloads": [row, row | {"repeat": 1} | edit]})


def test_pairwise_costs_exclude_setup_and_report_precheck_separately(tmp_path: Path) -> None:
    for arm, seconds in (("plain", 1), ("settings", 1.25), ("record", 2)):
        publish(tmp_path, arm, seconds)
    totals = {"steps": 2, "scheduled": 36, "launched": 48, "extra": 12}
    padding = {**totals, "padded": [{"scheduled": 18, "launched": 24, "steps": 2}]}
    write_json(tmp_path / "close/close.json", {"epochs": [{"epoch": 0, "seconds": 1000, "pass": True,
                                                           "padding": padding,
                                                           "prechecked": {"accepted": 1, "calls": 5}}]})
    result = report(tmp_path)
    costs = result["comparisons"]
    assert costs["record_over_plain"]["w"]["median"] == {
        "throughput_ratio": 0.5, "latency_p50_ratio": 2, "latency_p90_ratio": 2, "extra_percent": 100}
    assert costs["record_over_settings"]["w"]["median"]["extra_percent"] == pytest.approx(60)
    assert costs["settings_over_plain"]["w"]["median"]["extra_percent"] == pytest.approx(25)
    assert result["other_phases"]["close"][0]["prechecked"] == {"accepted": 1, "calls": 5}
    assert result["other_phases"]["close"][0]["padding"] == totals


@pytest.mark.parametrize("edit", [{"requests_sha256": "c" * 64}, {"warmup_sha256": "f" * 64},
                                  {"engine": 1}, {"outputs": []}, {"outputs": ["tokens:" + "b" * 64]}, {"warmup_s": None},
                                  {"warmup_s": True}, {"warmup_s": float("inf")}, {"repeat": True},
                                  {"served": summary([(1, 10)], 1) | {"requests": True}},
                                  {"served": summary([(1, 10)], 1) | {"output_tokens": 10.0}},
                                  {"served": summary([(1, 10)], 1) | {"latency_p90_s": True}},
                                  {"served": summary([(1, 10)], 1) | {"latency_p90_s": 0.5}},
                                  {"served": summary([(1, 10)], 1) | {"latency_p90_s": 2}},
                                  {"pass": False}, {"dataset": "changed"}, {"served": summary([(1, 10)], 0.5) |
                                   {"tokens_per_s": 5}}])
def test_one_bad_repeat_disqualifies_the_pair(tmp_path: Path, edit: dict) -> None:
    publish(tmp_path, "plain", 1)
    publish(tmp_path, "record", 1, **edit)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_empty_directory_supplies_no_comparison(tmp_path: Path) -> None:
    assert not report(tmp_path)["comparisons"]


def test_report_rejects_reused_repeat_and_different_prefix_policy(tmp_path: Path) -> None:
    import json

    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["prefix_policy"] = "isolated"
        for i, row in enumerate(doc["workloads"]):
            row["repeat"] = i
            if i:
                row.update(requests_sha256="c" * 64, warmup_sha256="f" * 64)
        write_json(path, doc)
    assert report(tmp_path)["comparisons"]["record_over_plain"]["w"]["pairs"] == 2
    path = tmp_path / "record/record.json"
    doc = json.loads(path.read_text())
    doc["workloads"][1]["repeat"] = 0
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    doc["workloads"][1]["repeat"] = 1
    doc["provenance"]["prefix_policy"] = "shared"
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_replay_coverage_binds_the_measured_epoch_to_every_rank_and_step() -> None:
    from benchmarks.serving.benchmark import replay_evidence

    measured = [{"epoch": 3, "pass": True, "served": {"output_tokens": 2}}]
    plan = [dict(replay_block=0, step=s, by_rank=[3] * 8) for s in range(2)]
    closed = [{"epoch": 3, "pass": True, "launch_plan": plan}]
    rows = [dict(replay_block=0, step=s, rank=r, aligned=3, planned=3, tokens=True, served_tokens=2 * s)
            for s in range(2) for r in range(8)]

    def check(items, **changes):
        figure = dict(steps=2, steps_tokens_equal=2, aligned=48, planned=48, rows=items)
        return replay_evidence(measured, closed, [{"epoch": 3, "pass": True, "aligned": figure} | changes], 8)

    assert check(rows) is None
    plan.append(dict(replay_block=1, step=2, by_rank=[1] * 8))
    assert "planned steps" in check(rows)
    plan.pop()
    plan[0]["by_rank"][:2] = [2, 4]  # same aggregate, different ranks
    assert "step 0 rank 0" in check(rows)
    # Even if both documents agree on the offsetting errors, the plan is impossible.
    shifted = [dict(rows[0], planned=2, aligned=2), dict(rows[1], planned=4, aligned=4), *rows[2:]]
    assert "planned launch count differs across ranks" in check(shifted)
    plan[0]["by_rank"][:2] = [3, 3]
    assert "close plan" in check([r | {"replay_block": 2} for r in rows])
    assert check(rows, plans_only=True)
    assert check(rows, epoch=4)
    assert check(rows[:-1])
    assert check(rows + [rows[0]])
    assert check([r | {"served_tokens": 1} if r["step"] else r for r in rows])
    for change in ({"step": 4}, {"rank": 8}, {"aligned": 2}, {"tokens": False}, {"served_tokens": 0}):
        assert check(rows[:-1] + [rows[-1] | change])
    controlled = [r if r["step"] else r | {"served_tokens": 1} for r in rows]
    assert check(controlled)
    measured[0]["boundary_tokens"] = 1
    assert check(controlled) is None
    assert check(rows)


@pytest.mark.parametrize("drivers", [(None, None), ("1", "2")])
def test_unverified_or_different_driver_preserves_observations_only(tmp_path: Path, drivers) -> None:
    import json

    for arm, driver in zip(("plain", "record"), drivers, strict=True):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["inventory"]["driver"] = driver
        write_json(path, doc)
    result = report(tmp_path)
    assert "excluded" in result["comparisons"]["record_over_plain"]["w"]
    assert len(result["observations"]["record"]) == 2


def test_paced_load_only_compares_delivery_and_latency(tmp_path: Path) -> None:
    import json

    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["traffic"] = {"rate": 2, "timing_seed": 17}
        for row in doc["workloads"]:
            row["served"].update(last_arrival_s=0.2, dispatch_lag_p90_s=0.01, dispatch_lag_max_s=0.01, http_p90_s=0.79)
        write_json(path, doc)
    result = report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    assert result["median"] == {"delivered_throughput_ratio": 1, "latency_p50_ratio": 1, "latency_p90_ratio": 1}
    from benchmarks.serving.benchmark import figures_of

    plain = json.loads((tmp_path / "plain/plain.json").read_text())
    compact = figures_of(plain, doc, None, None)["w"]
    assert compact["recording_delivered_throughput_ratio"] == 1
    for trial in compact["trials"]:
        assert trial["recording_delivered_throughput_ratio"] == 1
        assert "recording_throughput_ratio" not in trial
    doc["workloads"][0]["served"]["last_arrival_s"] = 0.5
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_stream_report_preserves_zero_bursts_without_inventing_ratios(tmp_path: Path) -> None:
    import json

    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["response_mode"] = "stream"
        for r in doc["workloads"]:
            r["served"].update(ttft_p95_s=.1 if arm == "plain" else .11, tpot_requests=1, tpot_p95_s=.02)
        if arm == "plain":
            doc["workloads"][1]["served"]["tpot_p95_s"] = 0
        write_json(path, doc)
    result = report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    assert result["median"]["ttft_p95_ratio"] == pytest.approx(1.1)
    assert result["samples"][0]["tpot_p95_ratio"] == 1
    assert "tpot_p95_ratio" not in result["median"]
    assert result["median"]["tpot_p95_delta_s"] == .01
    del doc["workloads"][0]["served"]["ttft_p95_s"]
    write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_review_from_checkout_without_site_packages(tmp_path: Path) -> None:
    publish(tmp_path, "plain", 1.0)
    publish(tmp_path, "record", 1.2)
    out = tmp_path / "review.json"
    subprocess.run([sys.executable, "-E", "-S", "-m", "benchmarks.serving.report", str(tmp_path), "--out", str(out)],
                   cwd=Path(__file__).resolve().parents[3], check=True)
    assert json.loads(out.read_text()) == report(tmp_path)


def test_stock_policy_checked_against_both_launches(tmp_path):
    engine = {"seed": 0, "max_num_seqs": 16, "max_num_batched_tokens": 128}
    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"].update(engine=engine, stock_scheduler="default")
        doc["launch"] = {"arguments": {"seed": 0} if arm == "plain" else engine, "environment": {}}
        write_json(path, doc)
    result = report(tmp_path)
    assert result["baseline"] == "stock with vLLM batch defaults"
    assert result["comparisons"]["record_over_plain"]["w"]["pairs"] == 2
    for arm in ("plain", "record"):
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        write_json(path, doc | {"launch": {"arguments": engine if arm == "plain" else {"seed": 0}, "environment": {}}})
        assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]
        write_json(path, doc)


@pytest.mark.parametrize("plan", [None, [["w", "w", "w"]], [["w"], ["w"]], [["w", "w"], ["later"]]])
def test_matching_partial_phases_cannot_qualify(tmp_path, plan):
    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["workload_plan"] = plan
        write_json(path, doc)
    result = report(tmp_path)
    assert "workload plan" in result["comparisons"]["record_over_plain"]["w"]["excluded"][0]
    assert "workload plan" in result["replay_coverage"]["reason"]
    assert "missing tensor parallel size" in result["replay_coverage"]["reason"]
    assert not result["replay_coverage"]["published_epochs_complete"]
    assert len(result["observations"]["plain"]) == 2


def test_stock_drift_visible_without_record_and_excludes_matching_drift(tmp_path: Path) -> None:
    changed = ["tokens:" + "c" * 64]
    publish(tmp_path, "plain", 1, outputs=changed)
    result = report(tmp_path)
    assert result["repeat_issues"]["plain"]["w"] == ["repeat 1 changed token IDs at request 0"]
    publish(tmp_path, "record", 1.1, outputs=changed)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_repeated_arms_cannot_both_change_requests_except_for_isolation(tmp_path: Path) -> None:
    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1, requests_sha256="c" * 64, warmup_sha256="f" * 64)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    for arm in ("plain", "record"):
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["prefix_policy"] = "isolated"
        write_json(path, doc)
    assert report(tmp_path)["comparisons"]["record_over_plain"]["w"]["pairs"] == 2


@pytest.mark.parametrize("case", ["complete", "mismatch", "drift", "interrupted", "failed"])
def test_figures_and_report_agree_on_the_entire_series(tmp_path: Path, case: str) -> None:
    from benchmarks.serving.benchmark import figures_of

    docs = {}
    for arm, seconds in (("plain", 1.0), ("record", 2.0)):
        edit = {}
        if case == "drift" or (case == "mismatch" and arm == "record"):
            edit["outputs"] = ["tokens:" + "b" * 64]
        if case == "failed" and arm == "record":
            edit["pass"] = False
        publish(tmp_path, arm, seconds, **edit)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        if case == "interrupted":
            doc["provenance"]["workload_plan"][0].append("w")
            write_json(path, doc)
        docs[arm] = doc
    compact = figures_of(docs["plain"], docs["record"], None, None)["w"]
    full = report(tmp_path)["comparisons"]["record_over_plain"]["w"]
    if case == "complete":
        assert [t["recording_throughput_ratio"] for t in compact["trials"]] == [0.5, 0.5]
        assert compact["recording_throughput_ratio"] == full["median"]["throughput_ratio"] == 0.5
        assert "recording_excluded" not in compact
    else:
        assert compact["recording_excluded"] == full["excluded"]
        assert "recording_throughput_ratio" not in compact
        assert all("recording_throughput_ratio" not in trial for trial in compact["trials"])


@pytest.mark.parametrize("case", ["complete", "token", "missing", "short", "empty", "drift", "missing_shape"])
def test_required_pairs_bind_figures_to_the_requested_series(tmp_path: Path, case: str) -> None:
    from benchmarks.serving.benchmark import main

    for arm in ("plain", "record"):
        if case == "empty" or (case == "missing" and arm == "record"):
            continue
        edit = {}
        if case == "drift" or (arm == "record" and case == "token"):
            edit["outputs"] = ["tokens:" + "b" * 64]
        publish(tmp_path, arm, 1, **edit)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        for row in doc["workloads"]:
            row["name"] = "1x8x10@1/256"
        doc["provenance"]["workload_plan"] = [[r["name"] for r in doc["workloads"]]]
        write_json(path, doc)
    args = ["figures", "--plain", str(tmp_path / "plain/plain.json"), "--store", str(tmp_path / "record"),
            "--out", str(tmp_path)]
    spec = "1x8x10,1x8x10"
    if case == "short":
        spec += ",1x8x10"
    if case == "missing_shape":
        spec += ",2x8x10,2x8x10"
    assert main([*args, "--require-paired", spec]) == (0 if case == "complete" else 1)
    result = json.loads((tmp_path / "result.json").read_text())
    if case in ("drift", "token"):
        assert result["1x8x10@1/256"]["recording_excluded"]
    assert main(args) == 0


def test_missing_or_numeric_digests_cannot_match(tmp_path: Path) -> None:
    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        for row in doc["workloads"]:
            row["requests_sha256"] = int("1" * 64)
        write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


@pytest.mark.parametrize("edit", [{"requests_before_isolation_sha256": "9" * 64},
                                  {"warmup_before_isolation_sha256": "1" * 64},
                                  {"warmup_before_isolation_sha256": None},
                                  {"requests_sha256": "a" * 64}, {"warmup_sha256": "c" * 64}])
def test_isolated_repeats_exclude_drift_even_when_both_arms_agree(tmp_path: Path, edit: dict) -> None:
    for arm in ("plain", "record"):
        publish(tmp_path, arm, 1, **({"requests_sha256": "c" * 64, "warmup_sha256": "f" * 64} | edit))
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"]["prefix_policy"] = "isolated"
        write_json(path, doc)
    assert "excluded" in report(tmp_path)["comparisons"]["record_over_plain"]["w"]


def test_single_rank_replay_rejects_boolean_and_fractional_count_types():
    from benchmarks.serving.evidence import replay_evidence

    record = {"epoch": 1, "pass": True, "served": {"output_tokens": 1}}
    close = dict(record, launch_plan=[dict(replay_block=0, step=0, by_rank=[1])])
    row = dict(replay_block=0, step=0, rank=0, aligned=1, planned=1, tokens=True, served_tokens=1)
    figure = dict(aligned=1, planned=1, steps=1, steps_tokens_equal=1, rows=[row])
    replay = dict(record, aligned=figure)
    assert replay_evidence([record], [close], [replay], 1) is None
    for bad_figure in (dict(figure, incomplete=True), dict(figure, first_divergence=row),
                       dict(figure, rows=[None]), dict(figure, rows=[dict(row, divergence_kind="layout")])):
        assert replay_evidence([record], [close], [dict(replay, aligned=bad_figure)], 1)
    for invalid in (True, 1.0):
        for field in ("aligned", "planned", "steps", "steps_tokens_equal"):
            bad = dict(replay, aligned={**figure, field: invalid})
            assert replay_evidence([record], [close], [bad], 1)
        assert replay_evidence([record], [dict(close, epoch=invalid)], [replay], 1)
        assert replay_evidence([record], [close], [dict(replay, epoch=invalid)], 1)


def test_startup_diagnostics_never_sum_ranks_or_repeats(tmp_path):
    publish(tmp_path, "plain", 1)
    publish(tmp_path, "record", 2)
    before = report(tmp_path)
    assert before["startup"]["plain"] == [{"engine": 0, "startup_s": 123}]
    key = "d" * 64
    log = tmp_path / "plain/plain-0.log"
    log.write_text(f"Using FlashInfer autotune cache file: /private/{key}/autotune_configs.json\n"
                   f"[Autotuner]: Loaded 19 configs from /private/{key}/autotune_configs.json\n"
                   f"[Autotuner]: Loaded 18 configs from /private/{key}/autotune_configs.json\n"
                   f"[Autotuner]: Saved 43 configs to /private/{key}/autotune_configs.json (24 new, 19 from previous config)\n"
                   f"[Autotuner]: Loaded 99 configs from /private/{'e' * 64}/autotune_configs.json\n"
                   "Model loading took 12.3 GiB memory and 9.3 seconds\n"
                   "Model loading took 12.3 GiB memory and 8.6 seconds\n"
                   "Graph capturing finished in 11 secs, took 1 GiB\n"
                   "Graph capturing finished in 8 secs, took 1 GiB\n"
                   "Tuning flashinfer::trtllm_fp8_block_scale_moe:  90%| 9/10 [01:18<00:02, 1s/it]\r"
                   "Tuning flashinfer::trtllm_fp8_block_scale_moe: 100%| 10/10 [01:19<00:00, 1s/it]\r"
                   "init engine (profile, create kv cache, warmup model) took 99.21 s\n")
    after = report(tmp_path)
    assert after["startup"]["plain"] == [dict(engine=0, startup_s=123, flashinfer_config_digest=key,
        flashinfer_configs_loaded_max=19, flashinfer_configs_saved_max=43, model_load_max_s=9.3, graph_capture_max_s=11, moe_tuning_max_s=79, engine_init_s=99.21)]
    assert before["comparisons"] == after["comparisons"]
    log.write_text(log.read_text() * 2)
    assert report(tmp_path)["startup"] == before["startup"]


@pytest.mark.parametrize("case", ["no-stock", "drifting-stock", "settings-drift", "different-ids",
                                  "different-env", "missing-launch", "different-args", "missing-settings"])
def test_recorder_cost_has_an_independent_strict_denominator(tmp_path, case):
    from benchmarks.serving.benchmark import main

    spec = "1x8x10,1x8x10"
    name = "1x8x10@1/256"
    for arm, seconds in (("plain", 1), ("settings", 2), ("record", 3)):
        if (case == "no-stock" and arm == "plain") or (case == "missing-settings" and arm == "settings"):
            continue
        publish(tmp_path, arm, seconds)
        path = tmp_path / arm / f"{arm}.json"
        doc = json.loads(path.read_text())
        doc["provenance"].update(workload_plan=[[name, name]], stock_scheduler="matched")
        doc["launch"] = dict(arguments={"seed": 0}, environment={})
        for row in doc["workloads"]:
            row["name"] = name
            if case == "different-ids" and arm == "record":
                row["outputs"] = ["tokens:" + "b" * 64]
        if (case, arm) in (("drifting-stock", "plain"), ("settings-drift", "settings")):
            doc["workloads"][1]["outputs"] = ["tokens:" + "c" * 64]
        if case == "different-env" and arm == "record":
            doc["launch"]["environment"]["FLAG"] = "1"
        if case == "different-args" and arm == "settings":
            doc["launch"]["arguments"]["extra"] = 1
        if case == "missing-launch":
            del doc["launch"]
            del doc["provenance"]["stock_scheduler"]
        write_json(path, doc)

    args = ["figures", "--plain", str(tmp_path / "plain/plain.json"), "--store", str(tmp_path / "record"),
            "--settings", str(tmp_path / "settings/settings.json"), "--out", str(tmp_path)]
    accepted = case in ("no-stock", "drifting-stock")
    assert main([*args, "--require-recorder-pairs", spec]) == (0 if accepted else 1)
    result = json.loads((tmp_path / "result.json").read_text())[name]
    if accepted:
        assert result["record_over_settings_pairs"] == 2
        assert result["record_over_settings_throughput_ratio"] == pytest.approx(2 / 3)
        assert "recording_throughput_ratio" not in result
        assert main([*args, "--require-recorder-pairs", spec, "--require-paired", spec]) == 1
    else:
        assert "record_over_settings_throughput_ratio" not in result


def test_unreadable_log_keeps_engine_time_without_publishing_the_path(tmp_path):
    from benchmarks.serving.startup import engines

    (tmp_path / "plain/plain-0.log").mkdir(parents=True)
    rows = engines(tmp_path, "plain", [{"engine": 0, "startup_s": 123}])
    assert rows == [{"engine": 0, "startup_s": 123, "log_read_error": "IsADirectoryError"}]
