"""``serve_tax.py run --switch-after N`` on stand-ins for the server and vLLM's client: the switch falls between pass N
and pass N + 1, once, and each pass's record says which side of it the pass is on."""
from __future__ import annotations

import json
import subprocess
from argparse import Namespace as NS
from pathlib import Path

import pytest
import serve_tax as S
from verity import ports


def serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *flags: str) -> list[str]:
    """Serve ``compiled`` on the stand-ins with ``flags``; what happened, in order: each pass sent and each switch."""
    events: list[str] = []
    for name, stub in {"signal": NS(signal=lambda *a: None, SIGTERM=15), "open_files": lambda: 4096,
                       "source_commit": lambda: "c0ffee", "check_plugins": lambda env, arm: None,
                       "wait_ready": lambda server, port, startup_s: None, "nvml": lambda: (None, "no NVML here"),
                       "scrape": lambda port: dict.fromkeys(S.SCHEDULE, 0.0), "versions": lambda: {},
                       "stop": lambda server, grace_s: "exited", "end_of_text_ids": lambda ck: [1],
                       "reset_prefix_cache": lambda port: True,
                       "switch": lambda arm, port, served, private, passes: events.append(
                           "switch after " + "+".join(f"{x:g}" for *_, x in passes)) or {"epoch": None},
                       "parse_datasets": lambda given, loads, fetch_missing=False: {"chat": "/data"}}.items():
        monkeypatch.setattr(S, name, stub)
    monkeypatch.setattr(ports, "free_port", lambda: 8000)
    monkeypatch.setattr(S.subprocess, "Popen", lambda argv, **how: NS(returncode=0, poll=lambda: 0))

    def client(argv: list[str], stdout: object, stderr: object, env: dict) -> subprocess.CompletedProcess:
        events.append(argv[argv.index("--request-id-prefix") + 1])
        d = Path(argv[argv.index("--result-dir") + 1])
        (d / S.RESULT).write_text(json.dumps({"completed": 1, "failed": 0, "total_input_tokens": 10,
                                              "total_output_tokens": 5, "duration": 2.0, "output_throughput": 2.5,
                                              "total_token_throughput": 7.5, "request_throughput": 0.5,
                                              "request_goodput": 0.5}))
        return subprocess.CompletedProcess(argv, 0)

    real = S.drive_bench
    monkeypatch.setattr(S, "drive_bench", lambda *args, **how: real(*args, run=client, **how))
    assert S.main(["run", "--checkpoint", "/ckpt", "--client", "vllm-bench", "--warm-s", "0", "--arm", "compiled",
                   "--model-id", "llama32-1b", "--loads", "chat=8", "--out", str(tmp_path / "out"), *flags]) == 0
    return events


def test_the_switch_falls_once_between_its_passes_and_each_pass_says_its_side(tmp_path: Path,
                                                                              monkeypatch: pytest.MonkeyPatch):
    assert serve(tmp_path, monkeypatch, "--reps", "4", "--switch-after", "2") == [
        "chat@8-r1-", "chat@8-r2-", "switch after 2+2", "chat@8-r3-", "chat@8-r4-"]
    out = tmp_path / "out"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["switched"] == {"after": 2, "epoch": None}
    assert [x["switched"] for x in meta["loads"]] == [False, False, True, True]
    assert [json.loads((out / "chat@8" / f"rep-{r}" / "meta.json").read_text())["switched"] for r in (1, 2, 3, 4)] == [
        False, False, True, True]
    assert [r["switched"] for r in S.arm_metrics(out)["loads"]["chat@8"]] == [False, False, True, True]
    assert S.arm_metrics(out)["switch"] == {"after": 2, "epoch": None}


def test_the_switch_is_handed_the_counted_passes_before_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Each with its client's seconds, for the epoch's own record of them; a pass left out is not one."""
    assert serve(tmp_path, monkeypatch, "--reps", "4", "--leave-out", "1", "--switch-after", "2")[2] == "switch after 2"


def test_the_epochs_record_over_serving_seconds_is_its_boundaries_and_its_recorder():
    """Its interval is over the boundaries; with no boundary in the passes it is the recorder's alone; an unknown cost
    or recorder gives none."""
    r = S.record_share([0.1, 0.3], 0.2, 100.0)
    assert r["cost_s"] == pytest.approx(0.4) and r["share"] == pytest.approx(0.006)
    assert r["ci95"][0] < r["share"] < r["ci95"][1]
    assert S.record_share([], 0.2, 100.0) == {"cost_s": 0, "share": pytest.approx(0.002), "ci95": None}
    for costs, recorder in (([0.1, None], 0.2), ([0.1], None)):
        assert S.record_share(costs, recorder, 100.0) == {"cost_s": None, "share": None, "ci95": None}


def test_without_a_switch_no_pass_names_a_side(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert not any(e.startswith("switch") for e in serve(tmp_path, monkeypatch, "--reps", "2"))
    meta = json.loads((tmp_path / "out" / "meta.json").read_text())
    assert "switched" not in meta and all("switched" not in x for x in meta["loads"])


def test_a_switch_with_no_counted_pass_on_a_side_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(SystemExit, match="--switch-after 1: .* more than --leave-out 1"):
        serve(tmp_path, monkeypatch, "--reps", "3", "--leave-out", "1", "--switch-after", "1")


def test_a_load_that_repeats_its_schedule_is_of_sessions_and_sent_one_way(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(SystemExit, match="send a sessions load: every load given is one"):
        serve(tmp_path, monkeypatch, "--reps", "2", "--one-user-at-a-time")
    with pytest.raises(SystemExit, match="give one"):
        serve(tmp_path, monkeypatch, "--reps", "2", "--one-user-at-a-time", "--arrivals-from", str(tmp_path))
