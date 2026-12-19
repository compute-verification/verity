"""session.sh's Python on fake logs and marks: each step's row, the refusal it names, and the summary."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("session", Path(__file__).resolve().parents[3] / "benchmarks/recording_overhead/session.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

BASE = Path(__file__).resolve().parents[3] / "tests/adapters/vllm/fixtures/configs/GLM53.config.json"
TRACEBACK = """INFO starting
Traceback (most recent call last):
  File "run.py", line 9, in main
verity_vllm.errors.Refused: pin-missing: rank 3: nccl-algorithm not armed
"""


def marks(path: Path, *events: tuple[str, str, dict]) -> None:
    path.write_text("".join(json.dumps({"stage": s, "event": e, "t": float(i), **kw}) + "\n"
                            for i, (s, e, kw) in enumerate(events)))


def test_a_log_names_its_last_refusal_else_the_exit_and_its_last_line(tmp_path: Path) -> None:
    log = tmp_path / "x.log"
    log.write_text(TRACEBACK)
    assert F.refusal(log, 1) == ("pin-missing", "rank 3: nccl-algorithm not armed")
    log.write_text("Refused: no-such-reason: x\nnvcc fatal: no sm_103\n\n")
    assert F.refusal(log, 2) == ("exit 2", "nvcc fatal: no sm_103")
    assert F.refusal(tmp_path / "absent.log", 3) == ("exit 3", "no output")


def test_a_shell_steps_row_and_the_summary_of_every_step(tmp_path: Path) -> None:
    steps, log = tmp_path / "steps.jsonl", tmp_path / "build_selectors.log"
    F.main(["record", str(steps), "cpu_suite", "0", str(tmp_path / "cpu_suite.log"), "12"])
    log.write_text("BUILD started\nbuild_ext.py: csrc/x.cu: sha256 0f, not vLLM d9105ea80's 1a\n")
    F.main(["record", str(steps), "build_selectors", "1", str(log), "3"])
    F.main(["summary", str(steps), str(tmp_path), "c", "--current", "selector_ties", "--report"])
    s = json.loads((tmp_path / "summary.json").read_text())
    assert [(r["step"], r["ran"], r["pass"]) for r in s["steps"][:4]] == [
        ("cpu_suite", True, True), ("build_selectors", True, False), ("selector_ties", True, False),
        ("stage_checkpoint", False, None)]
    assert s["steps"][1]["reason"] == "exit 1" and "not vLLM d9105ea80's" in s["steps"][1]["detail"]
    assert s["steps"][2]["reason"] == "killed" and s["configuration"] == "c" and not s["ok"]
    assert len(s["steps"]) == len(F.STEPS)


def test_runs_stages_pass_with_a_refused_circuit_noted(tmp_path: Path) -> None:
    marks(tmp_path / "stages.jsonl", ("adapter", "start", {}), ("adapter", "end", {}), ("serve", "start", {}),
          ("serve", "end", {}), ("serve", "start", {}), ("serve", "end", {}), ("close_epoch", "start", {}),
          ("close_epoch", "end", {"value": "prefix-unattributed: why"}), ("replay_figure", "start", {}), ("replay_figure", "end", {}),
          ("precheck_figure", "start", {}), ("precheck_figure", "end", {}))
    shell = [F.row(s, True, seconds=1) for s in F.SHELL]
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in shell))
    s = F.summary(tmp_path / "steps.jsonl", tmp_path, "c", "", 0)
    assert s["ok"] and [r["seconds"] for r in s["steps"][len(F.SHELL):]] == [1, 3, 1, 1, 1]
    assert "prefix-unattributed: why" in s["steps"][F.STEPS.index("close_epoch")]["detail"]


def test_a_serve_failure_takes_the_servers_refusal(tmp_path: Path) -> None:
    marks(tmp_path / "stages.jsonl", ("adapter", "start", {}), ("adapter", "end", {}), ("serve", "start", {}),
          ("serve", "failed", {"reason": "RuntimeError", "detail": "the server exited 1 before it was ready"}))
    (tmp_path / "recording.log").write_text("(EngineCore pid=7) " + TRACEBACK.splitlines()[-1].replace(
        "pin-missing: rank 3: nccl-algorithm not armed", "setting-mismatch: environment: {} served"))
    rows = F.run_rows([json.loads(m) for m in (tmp_path / "stages.jsonl").read_text().splitlines()], 1, tmp_path)
    assert [(r["step"], r["pass"], r["reason"]) for r in rows] == [
        ("adapter", True, None), ("serve", False, "setting-mismatch")]
    (tmp_path / "recording.log").unlink()
    rows = F.run_rows([json.loads(m) for m in (tmp_path / "stages.jsonl").read_text().splitlines()], 1, tmp_path)
    assert (rows[-1]["reason"], rows[-1]["detail"]) == ("RuntimeError", "the server exited 1 before it was ready")


def test_a_failure_before_a_stages_mark_is_run_logs_and_an_open_stage_is_killed(tmp_path: Path) -> None:
    (tmp_path / "run.log").write_text(TRACEBACK)
    assert F.run_rows([], 1, tmp_path) == [F.row("adapter", False, "pin-missing", "rank 3: nccl-algorithm not armed")]
    assert F.run_rows([], None, tmp_path) == [F.row("adapter", False, "killed", "the job ended inside it")]
    assert F.run_rows([], 0, tmp_path) == []
    killed = F.summary(tmp_path / "steps.jsonl", tmp_path, "c", "run", None)["steps"]
    assert [r["reason"] for r in killed if r["ran"]] == ["killed"]
    opened = [{"stage": "adapter", "event": "start", "t": 0.0}]
    assert F.run_rows(opened, None, tmp_path)[0]["reason"] == "killed"
    assert F.run_rows(opened, 139, tmp_path)[0]["reason"] == "pin-missing"


def test_a_stage_marks_its_refusal_and_raises_it(tmp_path: Path) -> None:
    from verity_vllm.errors import Refused

    def refuse() -> None:
        raise Refused("epoch-open", "epoch 0 has not ended")
    with pytest.raises(Refused):
        F.timed(tmp_path / "m", "close_epoch", refuse)()
    assert F.timed(tmp_path / "m", "close_epoch", lambda: "why")() == "why"
    got = [json.loads(m) for m in (tmp_path / "m").read_text().splitlines()]
    assert [(m["event"], m.get("reason"), m.get("value")) for m in got] == [
        ("start", None, None), ("failed", "epoch-open", None), ("start", None, None), ("end", None, "why")]


def generated(name: str) -> bool:
    return "base" in F.supported()[name]["checkpoint"]


HUB = next(n for n in sorted(F.supported()) if not generated(n))
SMALL = next(n for n in sorted(F.supported()) if generated(n))


def test_the_configuration_and_its_selector_build(tmp_path: Path) -> None:
    names = sorted(F.supported())
    assert F.configuration(HUB) == HUB and (len(names) > 1 or F.configuration("") == HUB)
    with pytest.raises(SystemExit, match="name one of"):
        F.configuration("no-such")
    manifest = tmp_path / "manifest.json"
    want = F.supported()[HUB]["build"]["extensions"]["canonical-dsa-topk"]
    manifest.write_text(json.dumps({"builds": {"cc10.3": {"digest": want}}}))
    for name in (HUB, SMALL):
        F.selectors(manifest, name)
    manifest.write_text(json.dumps({"builds": {"cc10.3": {"digest": "0" * 128}}}))
    with pytest.raises(SystemExit, match="cc10.3 build is of sources 000"):
        F.selectors(manifest, SMALL)


def test_a_checkpoint_directory_without_the_pins_shards_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="shards not the pin's: \\['model-00001-of-"):
        F.stage(tmp_path, HUB, present=True)


def test_a_generated_checkpoint_fetches_only_its_bases_config_and_tokenizer(tmp_path: Path, monkeypatch) -> None:
    """The base's files the generator reads are the only ones fetched; the written checkpoint passes ``--present``
    and a cut shard does not."""
    fetched: list[list[str]] = []

    def snapshot_download(repo: str, revision: str, local_dir: Path, allow_patterns: list[str]) -> None:
        fetched.append(allow_patterns)
        (Path(local_dir) / "config.json").write_bytes(BASE.read_bytes())
        (Path(local_dir) / "tokenizer.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(F.generator(), "tensors", lambda cfg: iter([("lm_head.weight", "BF16", (4, 8)),
                                                                    ("model.norm.weight", "BF16", (8,))]))
    out = tmp_path / "stage"
    out.mkdir()
    F.stage(out, SMALL, present=False)
    assert fetched == [["config.json", *F.generator().COPIED]]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["stage"]
    assert (out / "tokenizer.json").read_text() == "{}"
    F.stage(out, SMALL, present=True)
    shard = next(out.glob("model-*.safetensors"))
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(SystemExit, match=f"{SMALL}: "):
        F.stage(out, SMALL, present=True)


def test_a_background_stagings_step_takes_the_seconds_it_took_passed_or_not(tmp_path: Path, monkeypatch) -> None:
    """session.sh stages beside the steps before it and waits for it at its own step, so that step's seconds are the
    ones the staging writes (``--took``), not the wait's."""
    ticks = iter([100.0, 152.5, 200.0, 207.0])
    monkeypatch.setattr(F.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(F, "stage", lambda directory, name, present: None)
    took = tmp_path / "stage.took"
    F.main(["stage", "--took", str(took), str(tmp_path), "c"])
    assert took.read_text() == "52.5\n"

    def refused(directory: Path, name: str, present: bool) -> None:
        sys.exit("shards not the pin's")
    monkeypatch.setattr(F, "stage", refused)
    with pytest.raises(SystemExit):
        F.main(["stage", "--took", str(took), str(tmp_path), "c"])
    assert took.read_text() == "7.0\n"
    session = (Path(__file__).resolve().parents[3] / "benchmarks/recording_overhead/session.sh").read_text()
    assert 'stage --took "$SCRATCH/stage.took"' in session and '"${took:-$((SECONDS - t0))}"' in session
