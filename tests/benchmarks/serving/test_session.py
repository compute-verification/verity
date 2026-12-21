"""session.py: the builds reused by digest or rebuilt saying why, the checkpoint staged or reused, and a job's phases
with what each needs, its time box and the summary's last line."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


F = load("serving_session", ROOT / "benchmarks/serving/session.py")
R = F.benchmark()
BASE = ROOT / "tests/adapters/vllm/fixtures/configs/GLM53.config.json"
TRACEBACK = """INFO starting
Traceback (most recent call last):
  File "run.py", line 9, in main
verity_vllm.errors.Refused: pin-missing: rank 3: nccl-algorithm not armed
"""


def generated(name: str) -> bool:
    return "base" in F.supported()[name]["checkpoint"]


HUB = next(n for n in sorted(F.supported()) if not generated(n))
SMALL = next(n for n in sorted(F.supported()) if generated(n))


def test_a_log_names_its_last_refusal_past_an_offset_else_the_exit_and_its_last_line(tmp_path: Path) -> None:
    log = tmp_path / "x.log"
    log.write_text(TRACEBACK)
    assert R.refusal(log, 1) == ("pin-missing", "rank 3: nccl-algorithm not armed")
    assert R.refusal(log, 1, len(TRACEBACK.encode())) == ("exit 1", "no output")
    log.write_text("Refused: no-such-reason: x\nnvcc fatal: no sm_103\n\n")
    assert R.refusal(log, 2) == ("exit 2", "nvcc fatal: no sm_103")
    assert R.refusal(tmp_path / "absent.log", 3) == ("exit 3", "no output")


def test_the_configuration_and_the_phases_and_time_boxes_named(tmp_path: Path) -> None:
    names = sorted(F.supported())
    assert F.configuration(HUB) == HUB and (len(names) > 1 or F.configuration("") == HUB)
    with pytest.raises(SystemExit, match="name one of"):
        F.configuration("no-such")
    assert F.phases("") == list(F.DEFAULT) and "cpu" not in F.DEFAULT and F.phases("build, record") == ["build", "record"]
    with pytest.raises(SystemExit, match="'serve'"):
        F.phases("build serve")
    assert F.minutes("record=5,replay=0.5") == {"record": 5.0, "replay": 0.5}
    with pytest.raises(SystemExit, match="TIMEOUTS"):
        F.minutes("run=5")


@pytest.fixture
def builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """build_ext.py replaced by one that enters its digest's build for cc0.0 in a manifest, as build_ext.py does."""
    made: list[str] = []

    def compile_build(out: Path, kind: str, src: Path | None) -> None:
        made.append(kind)
        (out / "cc0.0").mkdir(parents=True)
        (out / "cc0.0" / "lib.so").write_bytes(kind.encode())
        (out / "manifest.json").write_text(json.dumps({"builds": {"cc0.0": {
            "digest": F.digests()[kind], "library": "cc0.0/lib.so", "sha256": hashlib.sha256(kind.encode()).hexdigest()}}}))
    monkeypatch.setattr(F, "compile_build", compile_build)
    return made


def test_a_build_of_these_sources_is_reused_and_another_rebuilt_saying_why(tmp_path: Path, builds, capsys) -> None:
    out, there = tmp_path / "build.json", tmp_path / "builds"
    first = F.build(there, SMALL, out, "0.0")
    assert builds == ["selectors", "stock"] and not any(v["reused"] for v in first.values())
    assert json.loads(out.read_text()) == first
    assert F.build(there, SMALL, out, "0.0") == {k: {**v, "reused": True} for k, v in first.items()}
    assert builds == ["selectors", "stock"] and "selectors: reused" in capsys.readouterr().out
    (Path(first["stock"]["path"]) / "cc0.0" / "lib.so").write_bytes(b"other")
    F.build(there, SMALL, out, "0.0")
    assert builds[2:] == ["stock"] and "lib.so is not the library its manifest names" in capsys.readouterr().out
    assert sorted(p.name for p in there.iterdir() if not p.name.startswith(".")) == sorted(
        Path(v["path"]).name for v in first.values())
    assert F.found(there, "stock", lambda: pytest.fail("one build: no card asked")) == Path(first["stock"]["path"])


def test_sources_not_the_configurations_digest_build_nothing(tmp_path: Path, builds, monkeypatch) -> None:
    monkeypatch.setattr(F, "digests", lambda: {"selectors": "0" * 128, "stock": "1" * 128})
    with pytest.raises(SystemExit, match="selectors' sources are digest 0000000000000000, supported.toml's .* names"):
        F.build(tmp_path / "builds", SMALL, tmp_path / "build.json", "0.0")
    assert builds == [] and not (tmp_path / "build.json").exists()


def test_a_checkpoint_directory_without_the_pins_shards_is_refused(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_bytes(BASE.read_bytes())
    with pytest.raises(SystemExit, match="shards not the pin's: \\['model-00001-of-"):
        F.stage(tmp_path, HUB, present=True)


def test_a_generated_checkpoint_fetches_only_its_bases_config_and_tokenizer_and_is_kept(tmp_path: Path, monkeypatch,
                                                                                        capsys) -> None:
    """The base's files the generator reads are the only ones fetched; the written checkpoint passes ``--present``
    and a cut shard does not; in WORK it is reused while it passes and staged again where it does not."""
    fetched: list[list[str]] = []

    def snapshot_download(repo: str, revision: str, local_dir: Path, allow_patterns: list[str]) -> None:
        fetched.append(allow_patterns)
        (Path(local_dir) / "config.json").write_bytes(BASE.read_bytes())
        (Path(local_dir) / "tokenizer.json").write_text("{}")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setattr(F.generator(), "tensors", lambda cfg: iter([("lm_head.weight", "BF16", (4, 8)),
                                                                    ("model.norm.weight", "BF16", (8,))]))
    out = tmp_path / "checkpoints" / SMALL
    F.kept(out, SMALL)
    assert fetched == [["config.json", *F.generator().COPIED]]
    assert sorted(p.name for p in out.parent.iterdir() if not p.name.startswith(".")) == [SMALL]
    assert (out / "tokenizer.json").read_text() == "{}"
    F.kept(out, SMALL)
    assert len(fetched) == 1 and f"reused {out}" in capsys.readouterr().out
    shard = next(out.glob("model-*.safetensors"))
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(SystemExit, match=f"{SMALL}: "):
        F.stage(out, SMALL, present=True)
    F.kept(out, SMALL)
    assert len(fetched) == 2 and "fails its check" in capsys.readouterr().out


def job(tmp_path: Path, phases: list[str], **kw) -> F.Job:
    (tmp_path / "out").mkdir(exist_ok=True)
    return F.Job(out=tmp_path / "out", scratch=tmp_path / "scratch", work=tmp_path / "work", name="j1",
                 configuration=SMALL, phases=phases, workloads="1x8x2", blocks="0", **kw)


def test_a_job_reads_its_own_record_and_plain_rows_or_the_named_jobs_never_another(tmp_path: Path) -> None:
    for name in ("j0", "j2"):
        store = tmp_path / "work" / "records" / name / "store"
        store.mkdir(parents=True)
        (store / "record.json").write_text("{}")
    assert job(tmp_path, []).store() is None
    assert job(tmp_path, [], record="j0").store() == tmp_path / "work" / "records" / "j0" / "store"
    assert job(tmp_path, [], record="j9").store() is None
    assert job(tmp_path, []).plain() == tmp_path / "work" / "plain" / "j1" / "plain.json"
    assert job(tmp_path, [], plain_job="j0").plain() == tmp_path / "work" / "plain" / "j0" / "plain.json"


def test_a_phase_whose_inputs_no_job_left_is_unmet_and_ends_the_job(tmp_path: Path, monkeypatch, capsys) -> None:
    ran: list[str] = []
    monkeypatch.setattr(F, "RUN", lambda argv, log, seconds, env: ran.append(argv[2]) or 0)
    monkeypatch.setattr(F, "digests", lambda: {"selectors": "a" * 128, "stock": "b" * 128})
    j = job(tmp_path, ["figures", "ties", "record", "close"])
    assert j({}) == 1
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert [(r["name"], r["pass"], r["reason"]) for r in s["phases"]] == [
        ("figures", True, None), ("ties", False, "unmet"), ("record", None, "not run"), ("close", None, "not run")]
    assert "the selectors' build (phase build)" in s["phases"][1]["detail"] and ran == ["figures"]
    assert s["phases"][2]["detail"] == "ties failed" and s["ok"] is False
    assert capsys.readouterr().out.splitlines()[-1].startswith("session: FAILED ties: unmet: needs the selectors'")


def test_a_phase_past_its_time_box_is_killed_and_named_and_a_failed_items_refusal_is_the_phases(
        tmp_path: Path, monkeypatch, capsys) -> None:
    j = job(tmp_path, ["replay", "close", "figures"], minutes={"close": 0.5}, checkpoint=tmp_path / "ck")
    (tmp_path / "ck").mkdir()
    (tmp_path / "ck" / "config.json").write_text("{}")
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    store = tmp_path / "work" / "records" / "j1" / "store"
    store.mkdir(parents=True)
    (store / "record.json").write_text("{}")
    asked: list[float] = []

    def run(argv, log, seconds, env) -> int | None:
        asked.append(seconds)
        if argv[2] == "close":
            return None
        R.write_json(tmp_path / "out" / "replay" / "replay.json", {"epochs": [
            R.row("1x8x2@1/256", True), R.row("4x64x16@4/256", False, "launch-diverged", "step 3 rank 0: grid")]})
        return 1
    monkeypatch.setattr(F, "RUN", run)
    assert j({}) == 1
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert asked == [F.MINUTES["replay"] * 60]
    assert [(r["name"], r["reason"]) for r in s["phases"]] == [
        ("replay", "launch-diverged"), ("close", "not run"), ("figures", "not run")]
    assert s["phases"][0]["detail"] == "4x64x16@4/256: step 3 rank 0: grid" and len(s["phases"][0]["items"]) == 2
    assert capsys.readouterr().out.splitlines()[-1] == \
        "session: FAILED replay: launch-diverged: 4x64x16@4/256: step 3 rank 0: grid"
    asked.clear()
    assert job(tmp_path, ["close", "replay"], minutes={"close": 0.5}, checkpoint=tmp_path / "ck")({}) == 1
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert asked == [30.0] and [(r["name"], r["reason"]) for r in s["phases"]] == [
        ("close", "timeout"), ("replay", "not run")]


def test_a_job_asked_to_end_marks_its_phase_killed(tmp_path: Path, monkeypatch) -> None:
    def ended(argv, log, seconds, env):
        raise F.Killed("SIGTERM")
    monkeypatch.setattr(F, "RUN", ended)
    assert job(tmp_path, ["figures"])({}) == 143
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert (s["phases"][0]["reason"], s["ok"]) == ("killed", False)


def test_two_jobs_building_at_once_build_each_kind_once(tmp_path: Path, builds) -> None:
    """The second job waits on the first's lock and reuses what it put in WORK."""
    import threading

    got: list[dict] = []
    jobs = [threading.Thread(target=lambda i=i: got.append(F.build(tmp_path / "builds", SMALL,
                                                                    tmp_path / f"build{i}.json", "0.0")))
            for i in range(2)]
    for t in jobs:
        t.start()
    for t in jobs:
        t.join()
    assert sorted(builds) == ["selectors", "stock"]
    assert sorted(g["stock"]["reused"] for g in got) == [False, True]
    assert {g["stock"]["path"] for g in got} == {got[0]["stock"]["path"]}


def test_the_settings_arm_serves_with_the_selectors_and_leaves_its_rows_beside_plains(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    j = job(tmp_path, ["settings"], checkpoint=tmp_path)
    (tmp_path / "config.json").write_text("{}")
    argv, env, leaves = j.phase("settings")
    assert argv[2] == "settings" and "--stock-topk" not in argv and "--store" not in argv
    assert env["VERITY_VLLM_SELECTORS"] == str(tmp_path / "selectors")
    assert leaves == [j.plain().with_name("settings.json")]
    figures = j.phase("figures")[0]
    assert figures[figures.index("--settings") + 1] == str(j.plain().with_name("settings.json"))


def test_the_plain_arm_is_given_vllms_own_top_k_built_for_the_card(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    j = job(tmp_path, ["plain"], checkpoint=tmp_path)
    (tmp_path / "config.json").write_text("{}")
    argv, env, _ = j.phase("plain")
    assert argv[argv.index("--stock-topk") + 1] == str(tmp_path / "stock")
    assert env["VERITY_VLLM_SELECTORS"] == str(tmp_path / "selectors")


def test_job_propagates_stock_policy_to_every_serving_phase(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    (tmp_path / "config.json").write_text("{}")
    j = job(tmp_path, ["plain", "settings", "record"], checkpoint=tmp_path, stock_scheduler="default")
    for arm in j.phases:
        argv, _, _ = j.phase(arm)
        assert argv[argv.index("--stock-scheduler") + 1] == "default"


def test_pair_requirement_only_reaches_figures_and_preserves_the_requested_series(tmp_path: Path) -> None:
    assert "--require-paired" not in job(tmp_path, ["figures"]).phase("figures")[0]
    j = job(tmp_path, ["figures"], require_paired=True)
    j.workloads = "1x8x2,1x8x2,4x8x2,4x8x2"
    argv = j.phase("figures")[0]
    assert argv[argv.index("--require-paired") + 1] == j.workloads
    with pytest.raises(SystemExit, match="needs the figures phase"):
        F.main(["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL,
                "--phases", "record", "--require-paired"])
    with pytest.raises(SystemExit, match="at least two"):
        F.main(["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL,
                "--phases", "plain record figures", "--workloads", "1x8x2,1x8x2,2x8x2", "--require-paired"])


@pytest.mark.parametrize(("change", "reason"), [
    ("stock", "stock-repeat-failed"), ("record", "record-repeat-failed"),
    ("tokens", "different-output-ids"), ("requests", "unmatched-trials"),
    ("missing", "missing-request-digest"), ("partial", "incomplete-pairs"), ("unknown", "exit 1"),
])
@pytest.mark.parametrize("base", ["plain", "settings"])
def test_failed_figures_reports_only_an_observed_pairing_problem(tmp_path, monkeypatch, change, reason, base):
    j = job(tmp_path, ["figures"], require_paired=base == "plain", require_recorder_pairs=base == "settings")
    if base == "settings":
        reason = reason.replace("stock-", "settings-")
    monkeypatch.setattr(F, "RUN", lambda *args: 1)
    row = {"name": "w", "pass": True, "dataset": "d", "requests_sha256": "a" * 64,
           "warmup_sha256": "b" * 64, "served": {"output_tokens": 2, "requests": 1},
           "outputs": ["tokens:" + "c" * 64]}
    for arm in (base, "record"):
        rows = [row.copy(), row.copy()]
        if change == ("stock" if arm == base else "record"):
            rows[1]["outputs"] = ["tokens:" + "d" * 64]
        if arm == "record":
            if change == "partial":
                rows.pop()
            for r in rows:
                if change == "tokens":
                    r["outputs"] = ["tokens:" + "e" * 64]
                elif change == "requests":
                    r["requests_sha256"] = "f" * 64
                elif change == "missing":
                    del r["warmup_sha256"]
        j.rows[arm] = {"pass": True, "items": rows}
    result = j.go("figures", {})
    assert result["pass"] is False and result["reason"] == reason


@pytest.mark.parametrize(("pins", "capture", "label"), [
    ("a", "a", "same"), ("b", "b", "pins"), ("a", "b", "record"),
    ("b", "a", "revert"), ("b", "c", "both"), ("a", "drift", "driftr"),
])
def test_three_arm_failure_reports_output_pattern_in_first_seen_order(tmp_path, monkeypatch, pins, capture, label):
    j = job(tmp_path, ["figures"], require_paired=True)
    monkeypatch.setattr(F, "RUN", lambda *args: 1)
    for arm, token in (("plain", "a"), ("settings", pins), ("record", capture)):
        rows = []
        for i in range(2):
            for name in ("z", "a"):
                value = "a" if name == "a" else ("ab"[i] if token == "drift" else token)
                rows.append(dict(name=name, dataset=name, requests_sha256="a" * 64, warmup_sha256="b" * 64,
                                 served={"output_tokens": 2, "requests": 1}, outputs=["tokens:" + value * 64],
                                 **{"pass": True}))
        j.rows[arm] = {"pass": True, "items": rows}
    result = j.go("figures", {})
    assert result["pass"] is False and result["reason"] == f"ids-{label}-same"
    assert F.output_pattern(rows, rows[:-1], rows, isolated=False) is None


@pytest.mark.parametrize(("failure", "score", "expected"), [
    ("close", True, ["plain", "record", "close", "figures"]),
    ("replay", True, ["plain", "record", "close", "replay", "figures"]),
    ("replay", False, ["plain", "record", "close", "replay", "figures"]),
    ("record", True, ["plain", "record"]),
])
def test_strict_local_figures_can_survive_offline_failure(tmp_path, monkeypatch, failure, score, expected, capsys):
    phases = ["plain", "record", "close", "replay", "figures"]
    ran = []

    def go(self, name, env):
        ran.append(name)
        passed = score if name == "figures" else name != failure
        return R.row(name, passed, None if passed else "failed", None)

    monkeypatch.setattr(F.Job, "go", go)
    j = job(tmp_path, phases, require_paired=True)
    assert j({}) == 1 and ran == expected
    assert j.summary()["ok"] is False
    assert j.rows["figures"]["pass"] is (score if "figures" in ran else None)
    assert f"session: FAILED {failure}:" in capsys.readouterr().out


@pytest.mark.parametrize("opts", [{}, {"record": "old", "require_paired": True},
                                  {"plain_job": "old", "require_paired": True}])
def test_no_independent_scoring_on_legacy_or_borrowed_arms(tmp_path, monkeypatch, opts):
    monkeypatch.setattr(F.Job, "go", lambda self, name, env: R.row(name, name != "close"))
    j = job(tmp_path, ["plain", "record", "close", "figures"], **opts)
    assert j({}) == 1 and j.rows["figures"]["pass"] is None


@pytest.mark.parametrize("defect", ["none", "missing", "corrupt", "config", "network"])
def test_checkpoint_checks_completed_shards_during_download(tmp_path, monkeypatch, defect):
    from threading import Event

    checked = Event()
    want = dict(repo="fixture", revision="pinned", config_sha256=hashlib.sha256(b"config").hexdigest(),
                safetensors_sha256={name: hashlib.sha256(name.encode()).hexdigest()
                                    for name in ("first.safetensors", "last.safetensors")})
    monkeypatch.setattr(F, "pin", lambda *args: want)

    def metadata(repo, *, revision, local_dir, allow_patterns):
        assert repo == "fixture" and revision == "pinned" and "*.safetensors" not in allow_patterns
        (local_dir / "config.json").write_bytes(b"incorrect" if defect == "config" else b"config")

    def download(repo, *, filename, revision, local_dir):
        assert defect != "config", "invalid metadata must prevent weight transfers"
        assert repo == "fixture" and revision == "pinned" and filename in want["safetensors_sha256"]
        if filename == "last.safetensors":
            assert checked.wait(5), "verification waited for the whole checkpoint"
            if defect == "network":
                raise OSError("interrupted")
            if defect == "missing":
                return
        (local_dir / filename).write_bytes(b"bad" if defect == "corrupt" else filename.encode())

    verify = F.hub.check_shard

    def check(path, digest):
        result = verify(path, digest)
        if path.name == "first.safetensors":
            checked.set()
        return result

    monkeypatch.setattr(F.hub, "check_shard", check)
    hub = types.SimpleNamespace(snapshot_download=metadata, hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    if defect == "none":
        F.stage(tmp_path, HUB, present=False)
        monkeypatch.delitem(sys.modules, "huggingface_hub")
        F.stage(tmp_path, HUB, present=True)
    else:
        with pytest.raises(OSError if defect == "network" else SystemExit):
            F.stage(tmp_path, HUB, present=False)


@pytest.mark.parametrize("changed", ["s", "p", "r", "sp", "sr", "pr", "spr"])
@pytest.mark.parametrize("isolated", [False, True])
def test_three_arm_output_drift_requires_matching_inputs(changed, isolated):
    def arm(tag):
        rows = []
        for i in range(3):
            row = {"name": "w", "pass": True, "dataset": "d", "requests_sha256": "a" * 64,
                   "warmup_sha256": "b" * 64, "served": {"output_tokens": 4, "requests": 2},
                   "outputs": ["tokens:" + "a" * 64, "tokens:" + ("b" if tag in changed and i == 2 else "a") * 64]}
            if isolated:
                row.update(requests_before_isolation_sha256="a" * 64, warmup_before_isolation_sha256="b" * 64,
                           requests_sha256=str(i) * 64, warmup_sha256=str(i + 3) * 64)
            rows.append(row)
        return rows

    groups = [arm(tag) for tag in "spr"]
    assert F.output_pattern(*groups, isolated=isolated) == "ids-drift" + changed
    for row in groups[1]:
        row["dataset"] = "other"
    assert F.output_pattern(*groups, isolated=isolated) == "ids-unpaired"
    groups[1][1]["outputs"] = []
    assert F.output_pattern(*groups, isolated=isolated) == "ids-invalid"
    del groups[0][0]["warmup_sha256"]
    assert F.output_pattern(*groups, isolated=isolated) == "ids-missing"
    assert F.output_pattern(*[rows[:1] for rows in groups], isolated=isolated) == "ids-short"


def test_four_shape_diagnosis_fits_the_summary_without_dropping_any_shape():
    def rows(dataset):
        return [{"name": name, "dataset": dataset, "pass": True, "requests_sha256": "a" * 64,
                 "warmup_sha256": "b" * 64, "served": {"output_tokens": 1, "requests": 1},
                 "outputs": ["tokens:" + "a" * 64]} for name in "abcdabcd"]

    reason = F.output_pattern(rows("a"), rows("a"), rows("b"), isolated=False)
    assert reason == "ids-unpaired-unpaired-unpaired-unpaired"
    assert len(reason) <= 40


def test_replay_summary_only_publishes_known_divergence_categories():
    from typing import get_args

    from verity_vllm.replay.align import DivergenceKind

    first = {"detail": "private"}
    item = {"reason": "launch-diverged", "aligned": {"first_divergence": first}}
    for kind in get_args(DivergenceKind):
        first["divergence_kind"] = kind
        assert F.failure_reason("replay", item) == "launch-" + kind
        assert F.failure_reason("close", item) == "launch-diverged"
    first["divergence_kind"] = "private"
    assert F.failure_reason("replay", item) == "launch-diverged"


def test_invalid_request_range_fails_before_checkpoint_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Job, "__call__", lambda *a: pytest.fail("entered GPU job"))
    with pytest.raises(ValueError, match="LO-HI"):
        F.main(["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL,
                "--phases", "checkpoint record", "--workloads", "1x8-2x4"])


@pytest.mark.parametrize(("change", "reason"), [
    ("stable", None), ("drift", "stock-drift-1-2"), ("second", "stock-drift-2"),
    ("short", "invalid-stock-plan"), ("launch", "invalid-stock-launch"),
    ("namespace", "reused-stock-digest"), ("count", "invalid-stock-evidence"),
    ("digest", "invalid-stock-repeats"), ("inputs", "invalid-stock-repeats"),
    ("repeat", "invalid-stock-evidence"), ("missing", "invalid-stock-plan"),
])
def test_stock_only_gate_checks_live_results_before_cleanup(tmp_path, monkeypatch, change, reason):
    j = job(tmp_path, ["plain"], require_stable_stock=True, prefix_policy="isolated", stock_scheduler="default",
            prompt_profile="original,shipping,shipping,original")
    j.workloads = ",".join(["1x256x1"] * 4)
    listed = F.traffic.workloads(j.workloads, prompt_profile=j.prompt_profile)
    traffic = F.traffic.Traffic(model="m", vocabulary=154880, prefix_policy="isolated",
                                transform=lambda _, ids: list(reversed(ids)))
    rows = traffic.preview(listed, None, warmup=True)
    for w, row in zip(listed, rows, strict=True):
        row.update(workload=w._asdict(), warmup_s=1, served=dict(requests=1, output_tokens=1, wall_s=1,
                   tokens_per_s=1, latency_p50_s=1, latency_p90_s=1), outputs=["tokens:" + "a" * 64])
        row["pass"] = True
    doc = dict(arm="plain", workloads=rows, launch=dict(arguments={"seed": 0}, environment={}),
               provenance=dict(warmup=True, engine={"seed": 0}, stock_scheduler="default", prefix_policy="isolated",
                               workload_plan=[[w.name for w in listed]]))
    if change in ("drift", "second"):
        rows[2]["outputs"] = ["tokens:" + "b" * 64]
    if change == "drift":
        rows[3]["outputs"] = rows[2]["outputs"]
    if change == "short":
        rows.pop()
    if change == "launch":
        doc["launch"]["arguments"]["max_num_seqs"] = 8
    if change == "namespace":
        rows[1]["warmup_sha256"] = rows[0]["warmup_sha256"]
    if change == "count":
        for row in rows:
            row["served"]["output_tokens"] = 2
    if change == "digest":
        rows[0]["outputs"] = ["bad"]
    if change == "inputs":
        rows[3]["requests_before_isolation_sha256"] = "a" * 64
    if change == "repeat":
        rows[3]["repeat"] = 0

    def run(*args):
        if change != "missing":
            F.write_json(j.out / "plain" / "plain.json", doc)
        return 0

    monkeypatch.setattr(j, "phase", lambda name: ([], {}, []))
    monkeypatch.setattr(F, "RUN", run)
    result = j.go("plain", {})
    assert result["pass"] is (reason is None) and result["reason"] == reason


def test_stock_check_rejects_other_arms_or_singletons_before_launch(tmp_path):
    for phases, error in (("plain record", "only the current plain"), ("plain", "two repeats")):
        with pytest.raises(SystemExit, match=error):
            F.main(["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL,
                    "--phases", phases, "--workloads", "1x8x2", "--require-stable-stock"])


def test_recorder_comparison_requires_current_phases_and_repeats(tmp_path):
    j = job(tmp_path, ["settings", "record", "figures"], require_recorder_pairs=True)
    argv = j.phase("figures")[0]
    assert argv[argv.index("--require-recorder-pairs") + 1] == j.workloads
    assert "--require-paired" not in argv and "--plain" not in argv
    args = ["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL, "--require-recorder-pairs"]
    for phases in ("settings record", "plain record figures", "record figures settings", "settings figures"):
        with pytest.raises(SystemExit, match="current settings and record"):
            F.main([*args, "--phases", phases])
    with pytest.raises(SystemExit, match="at least two"):
        F.main([*args, "--phases", "settings record figures", "--workloads", "1x8x2"])


def test_recorder_figures_do_not_mask_a_failed_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Job, "go", lambda self, name, env: R.row(name, name != "replay"))
    j = job(tmp_path, ["settings", "record", "close", "replay", "figures"], require_recorder_pairs=True)
    assert j({}) == 1
    assert j.rows["figures"]["pass"] is True and j.summary()["ok"] is False


def test_hub_jobs_repeat_the_model_path_without_reusing_weights(tmp_path, monkeypatch):
    seen = []

    def run(job, env):
        stage = job.staged()
        assert stage.parent == tmp_path and stage.stat().st_mode & 0o777 == 0o700
        assert not list(stage.iterdir())
        seen.append(stage)
        (stage / "config.json").write_text("job-local")
        return 0

    monkeypatch.setattr(F.Job, "__call__", run)
    for name in ("a", "b"):
        assert F.main(["job", "--job", name, "--out", str(tmp_path / name), "--configuration", HUB,
                       "--phases", "checkpoint", "--checkpoint-stage", str(tmp_path)]) == 0
        assert not seen[-1].exists()
    assert seen[0] == seen[1]


def test_staging_never_adopts_an_existing_entry(tmp_path):
    first = F.private_stage(tmp_path, HUB)
    second = F.private_stage(tmp_path, HUB)
    assert second != first
    first.rmdir()
    first.symlink_to(second, target_is_directory=True)
    marker = second / "owner"
    marker.touch()
    third = F.private_stage(tmp_path, HUB)
    assert third not in (first, second) and not list(third.iterdir())
    assert first.is_symlink() and marker.exists()


def test_staging_identity_includes_manifest_and_build(tmp_path, monkeypatch):
    config = F.supported()[HUB]
    monkeypatch.setattr(F, "supported", lambda: {HUB: config})
    manifest = {"safetensors_sha256": {"weights": "a"}}
    monkeypatch.setattr(F, "pin", lambda *args: manifest)

    def path():
        directory = F.private_stage(tmp_path, HUB)
        directory.rmdir()
        return directory

    original = path()
    manifest["safetensors_sha256"]["weights"] = "b"
    changed = path()
    config["build"]["vllm"] = "different"
    assert len({original, changed, path()}) == 3


def test_failed_stage_cleans_only_the_jobs_fallback(tmp_path, monkeypatch):
    occupied = F.private_stage(tmp_path, HUB)
    marker = occupied / "owner"
    marker.touch()

    def fail(job, env):
        assert job.staged() != occupied
        (job.staged() / "partial").touch()
        raise RuntimeError("interrupted download")

    monkeypatch.setattr(F.Job, "__call__", fail)
    with pytest.raises(RuntimeError, match="interrupted download"):
        F.main(["job", "--job", "j", "--out", str(tmp_path), "--configuration", HUB,
                "--phases", "checkpoint", "--checkpoint-stage", str(tmp_path)])
    assert list(tmp_path.iterdir()) == [occupied] and marker.exists()


def test_generated_checkpoints_keep_random_paths(tmp_path):
    first = F.private_stage(tmp_path, SMALL)
    first.rmdir()
    assert F.private_stage(tmp_path, SMALL) != first


def test_hook_control_is_record_only_and_checks_before_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    (tmp_path / "config.json").write_text("{}")
    commands = []
    monkeypatch.setattr(F.Job, "__call__", lambda self, env: commands.append(self.phase("record")[0]) or 0)
    args = ["job", "--job", "j", "--out", str(tmp_path), "--configuration", SMALL,
            "--checkpoint", str(tmp_path), "--hook-control", "--prefix-policy", "isolated"]
    for phases, workloads in (("plain record", "1x1x1,1x1x1"), ("record", "1x1x1"),
                              ("record", "1x1x1,1x1x1,1x1x2/3,1x1x2/3")):
        with pytest.raises((ValueError, SystemExit), match="hook-control"):
            F.main([*args, "--phases", phases, "--workloads", workloads])
    assert not commands
    assert F.main([*args, "--phases", "record close replay", "--workloads", "1x1x1,1x1x1"]) == 0
    assert len(commands) == 1 and "--hook-control" in commands[0]


@pytest.mark.parametrize("suffix", ["-decode18", "-decode-through-10"])
def test_inherited_checkpoint_uses_a_distinct_stable_stage(tmp_path, monkeypatch, suffix):
    from verity_vllm.configuration import load

    entries = F.supported()
    variant = HUB + suffix
    assert entries[variant]["capture_sizes"] == list(load(variant).capture_sizes)
    monkeypatch.setattr(F, "supported", lambda: entries)
    original = F.private_stage(tmp_path, HUB)
    original.rmdir()
    extra = F.private_stage(tmp_path, variant)
    extra.rmdir()
    assert extra != original
    assert F.private_stage(tmp_path, variant) == extra
    entries[HUB]["build"]["vllm"] = "changed"
    extra.rmdir()
    assert F.private_stage(tmp_path, variant) != extra


def test_client_limit_reaches_all_local_arms_and_both_figures_checks(tmp_path, monkeypatch):
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    (tmp_path / "config.json").write_text("{}")
    expected = "8x256x32@1/256,8x256x32@1/256"

    def check(j, env):
        for arm in ("plain", "settings", "record"):
            argv, _, _ = j.phase(arm)
            assert argv[argv.index("--workloads") + 1] == expected
        argv, _, _ = j.phase("figures")
        for flag in ("--require-paired", "--require-recorder-pairs"):
            assert argv[argv.index(flag) + 1] == expected
        return 0

    monkeypatch.setattr(F.Job, "__call__", check)
    assert F.main(["job", "--out", str(tmp_path), "--job", "serial", "--configuration", HUB,
                   "--checkpoint", str(tmp_path), "--phases", "plain settings record figures",
                   "--workloads", "8x256x32,8x256x32", "--max-concurrency", "1",
                   "--prompt-profile", "extract", "--require-paired", "--require-recorder-pairs"]) == 0


def test_resume_interval_reaches_each_arm_and_replay(tmp_path, monkeypatch):
    def check(j, env):
        assert j.workloads == "4x16x24@2/4,1x64x24@1/4"
        assert j.resume_every == 4
        return 0

    monkeypatch.setattr(F.Job, "__call__", check)
    args = ["job", "--out", str(tmp_path), "--job", "resume", "--configuration", HUB,
            "--checkpoint", str(tmp_path), "--max-concurrency", "2", "--resume-every", "4"]
    with pytest.raises(SystemExit, match="in order"):
        F.main([*args, "--phases", "record replay"])
    args.extend(["--phases", "record close replay"])
    with pytest.raises(ValueError, match="without"):
        F.main([*args, "--workloads", "1x1x2/8"])
    assert F.main([*args, "--workloads", "4x16x24,1x64x24"]) == 0


def test_turnover_needs_a_continuing_request_and_another_arrival(tmp_path, monkeypatch):
    jobs = []
    monkeypatch.setattr(F.Job, "__call__", lambda job, env: jobs.append(job) or 0)
    args = ["job", "--out", str(tmp_path), "--job", "turnover", "--configuration", HUB,
            "--checkpoint", str(tmp_path), "--phases", "record close replay", "--require-turnover"]
    with pytest.raises(SystemExit, match="--resume-every"):
        F.main([*args, "--workloads", "4x16x24@2"])
    args.extend(["--resume-every", "4", "--workloads"])
    for spec in ("4x16x24@1", "4x16x24", "4x16x24@2,2x16x24@2"):
        with pytest.raises(ValueError, match="turnover"):
            F.main([*args, spec])
    assert not jobs
    assert F.main([*args, "4x16x24", "--max-concurrency", "2"]) == 0
    job, = jobs
    assert job.require_turnover and job.workloads == "4x16x24@2/4"


def test_compile_once_requires_an_ordered_current_recording(tmp_path, monkeypatch):
    jobs = []
    args = ["job", "--out", str(tmp_path), "--job", "compile", "--configuration", HUB,
            "--checkpoint", str(tmp_path), "--workloads", "1x64x24", "--compile-once"]
    monkeypatch.setattr(F.Job, "__call__", lambda job, env: jobs.append(job) or 0)
    for phases in ("record replay", "close replay record", "record close figures replay", "record close replay replay"):
        with pytest.raises(SystemExit, match="compile-once"):
            F.main([*args, "--phases", phases])
    args.extend(["--phases", "record close replay"])
    with pytest.raises(SystemExit, match="compile-once"):
        F.main([*args, "--record", "earlier"])
    assert F.main(args) == 0
    assert len(jobs) == 1 and jobs[0].compile_once
