"""benchmark.py's phases on the simulated vLLM of tests/adapters/vllm (its toy configuration, recorder and second engine):
the workload list on one engine start, a refused workload, closing and aligning from the store's files alone, and
session.py's job running the phases over a work directory shared by two jobs."""
from __future__ import annotations

import contextlib
import gc
import gzip
import importlib.util
import json
import sys
import threading
import weakref
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/adapters/vllm"))
import test_e2e as E  # noqa: E402

from verity_vllm.recorder import plugin  # noqa: E402

ENV = plugin.ENV


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


R = load("serving_benchmark", ROOT / "benchmarks/serving/benchmark.py")
F = load("serving_session", ROOT / "benchmarks/serving/session.py")
LONGEST = 6
"""The simulated server refuses a prompt longer than this, and serves on."""


class Simulated:
    """The simulated vLLM behind a server: a request is added and the engine stepped until it finishes; the recording
    arm's recorder as its setting in the environment states it."""

    def __init__(self, c: Any, x: Any, env: dict[str, str]) -> None:
        setting = json.loads(env[plugin.ENV]) if plugin.ENV in env else None
        recorder = E.IDLE if setting is None else plugin.Recorder(c, Path(setting["store"]), setting["every_steps"], {},
                                                                    x.serving(E.BUILD), deferred=setting.get("deferred", False))
        self.vllm, self.lock, self.n, self.env = E.Vllm(c, x, recorder), threading.Lock(), 0, env

    def post(self, body: dict[str, Any]) -> dict:
        if len(body["prompt"]) > LONGEST:
            raise RuntimeError(f"HTTP Error 400: the prompt is longer than {LONGEST} tokens")
        with self.lock:
            rid, self.n = f"r{self.n}", self.n + 1
            self.vllm.add(rid, list(body["prompt"]), body["max_tokens"], cache_salt=body.get("cache_salt"))
            request = self.vllm.requests[rid]
        while True:
            with self.lock:
                if rid not in self.vllm.requests:
                    return {"usage": {"completion_tokens": body["max_tokens"]},
                            "choices": [{"token_ids": request.all_token_ids[request.prompt:]}]}
                self.vllm.step()

    def alive(self) -> bool:
        return True

    def stop(self) -> None:
        pass


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    c, checkpoint = E.configuration(tmp_path / "toy", 1)
    x = E.extensions(True)
    launched: list[Simulated] = []

    def launch(arguments: Any, env: dict[str, str], port: int, log: Path, startup_s: float) -> Simulated:
        log.write_text("")
        launched.append(Simulated(c, x, env))
        return launched[-1]

    monkeypatch.setattr(R, "setup", lambda name, ck: (c, {"model": str(ck)}))
    monkeypatch.setattr(R, "named", lambda name: c)
    monkeypatch.setattr(R, "registries", lambda: x)
    monkeypatch.setattr(R, "clean_environment", lambda: None)
    monkeypatch.setattr(R, "launch", launch)
    monkeypatch.setattr(R, "second_engine", lambda *a: E.Second(*a))
    monkeypatch.setattr(R.os, "environ", dict(R.os.environ))
    monkeypatch.setattr(sys, "path", list(sys.path))
    return {"c": c, "checkpoint": checkpoint, "launched": launched}


def record(toy: dict[str, Any], out: Path, store: Path, listed: str, warmup: bool = False) -> tuple[int, dict]:
    rc = R.main(["record", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]), "--store", str(store),
                 "--workloads", listed, "--out", str(out), "--warmup" if warmup else "--no-warmup"])
    return rc, json.loads((out / "record.json").read_text())


def test_a_warmed_workload_is_timed_in_the_epoch_after_its_warm_up_which_close_and_replay_leave_out(
        toy, tmp_path: Path) -> None:
    rc, got = record(toy, tmp_path / "out", tmp_path / "store", "1x1x2,1x1x3", warmup=True)
    assert rc == 0 and got["warmups"] == [0, 2] and [r["epoch"] for r in got["workloads"]] == [1, 3]
    assert all({"startup_s", "warmup_s", "close_s", "served"} <= set(r) for r in got["workloads"])
    assert got["provenance"]["warmup"] is True
    assert all(r["boundary_tokens"] == 1 and r["warmup_close_s"] >= 0 for r in got["workloads"])
    assert [r["served"]["output_tokens"] for r in got["workloads"]] == [2, 3]
    assert [r["served"]["output_tokens"] for r in got["workloads"]] == [2, 3]
    assert [n for n, _ in R.epochs(tmp_path / "store")] == [1, 3]
    assert R.main(["close", "--store", str(tmp_path / "store"), "--out", str(tmp_path / "close")]) == 0
    assert [r["epoch"] for r in json.loads((tmp_path / "close" / "close.json").read_text())["epochs"]] == [1, 3]


def test_the_list_runs_each_workload_as_its_own_epoch_on_one_engine_per_boundary_interval(toy, tmp_path: Path) -> None:
    rc, got = record(toy, tmp_path / "out", tmp_path / "store", "1x1x2,2x2x3,1x1x4/2")
    assert rc == 0 and len(toy["launched"]) == 2
    assert got["provenance"]["workload_plan"] == [["1x1x2@1/256", "2x2x3@2/256"], ["1x1x4@1/2"]]
    assert [(r["name"], r["pass"], r["epoch"], r["engine"]) for r in got["workloads"]] == [
        ("1x1x2@1/256", True, 0, 0), ("2x2x3@2/256", True, 1, 0), ("1x1x4@1/2", True, 3, 1)]
    assert [r["served"]["output_tokens"] for r in got["workloads"]] == [2, 6, 4]
    assert [r["boundary_tokens"] for r in got["workloads"]] == [0, 1, 0]
    assert all(r["dataset"].startswith("generated:token-requests/v1:seed=0:") for r in got["workloads"])
    store = tmp_path / "store"
    assert [n for n, _ in R.epochs(store)] == [0, 1, 3]
    assert json.loads((store / "record.json").read_text()) == got
    posted = tmp_path / "out" / "store"
    assert (posted / "0" / "advice").is_file() and (posted / "1" / "boundaries" / "0" / "index.json").is_file()
    assert not list(posted.rglob("prompts")) and not list(posted.rglob("*.bin"))


def test_a_refused_workload_does_not_stop_the_next(toy, tmp_path: Path) -> None:
    rc, got = record(toy, tmp_path / "out", tmp_path / "store", f"1x1x2,1x{LONGEST + 1}x2,1x1x3")
    rows = got["workloads"]
    assert rc == 1 and [(r["pass"], r.get("epoch")) for r in rows] == [(True, 0), (False, 1), (True, 2)]
    assert rows[1]["reason"] == "RuntimeError" and "longer than" in rows[1]["detail"]
    assert len(toy["launched"]) == 1


@pytest.mark.parametrize("phase", ["close", "replay"])
def test_previous_epoch_is_collectible_before_compiling_next(phase, toy, tmp_path, monkeypatch):
    store = tmp_path / "store"
    assert record(toy, tmp_path / "out", store, "1x1x2,1x1x3")[0] == 0
    original = R.closing
    previous = []
    retained = []

    @contextlib.contextmanager
    def observe(*args, **kwargs):
        gc.collect()
        retained.append(any(ref() is not None for ref in previous))
        with original(*args, **kwargs) as pair:
            previous.append(weakref.ref(pair[0]))
            yield pair

    monkeypatch.setattr(R, "closing", observe)
    extra = ["--checkpoint", str(toy["checkpoint"])] if phase == "replay" else []
    assert R.main([phase, "--store", str(store), "--out", str(tmp_path / phase), *extra]) == 0
    assert retained == [False, False]


def test_a_store_closes_from_its_posted_files_alone(toy, tmp_path: Path) -> None:
    """`close` on the copy record leaves in its output, which holds no KV state, prompts or weights, gives what it
    gives on the store itself."""
    record(toy, tmp_path / "out", tmp_path / "store", "1x1x2,2x2x3")
    assert R.main(["close", "--store", str(tmp_path / "store"), "--out", str(tmp_path / "here")]) == 0
    assert R.main(["close", "--store", str(tmp_path / "out" / "store"), "--out", str(tmp_path / "there")]) == 0
    here, there = (json.loads((tmp_path / d / "close.json").read_text())["epochs"] for d in ("here", "there"))
    strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    assert strip(here) == strip(there) and [r["name"] for r in here] == ["1x1x2@1/256", "2x2x3@2/256"]
    assert all(r["pass"] and r["prechecked"]["calls"] > 0 for r in here)
    for r in here:
        assert len(r["advice_sha256"]) == 64
        assert [s["step"] for s in r["launch_plan"]] == list(range(len(r["launch_plan"])))
        assert r["launch_plan"] and all(s["by_rank"][0] > 0 for s in r["launch_plan"])
        assert r["padding"]["steps"] == len(r["launch_plan"])


def test_advice_limit_keeps_only_fully_planned_padding(toy, tmp_path, monkeypatch):
    from verity_vllm.compiler.epoch import Compiler
    from verity_vllm.errors import Refused

    store = tmp_path / "store"
    assert record(toy, tmp_path / "out", store, "1x1x2")[0] == 0

    def run(name, *args, reason="advice-too-long"):
        out = tmp_path / name
        assert R.main(["close", "--store", str(store), "--out", str(out), *args]) == 1
        item, = json.loads((out / "close.json").read_text())["epochs"]
        assert item["pass"] is False and item["reason"] == reason
        assert "program" not in item
        return item

    early = run("early", "--advice-bits", "1")
    assert "padding" not in early and "advice_sha256" not in early

    def limit(self, input_bits):
        raise Refused("advice-too-long", "after successful planning")

    monkeypatch.setattr(Compiler, "_check_inputs", limit)
    late = run("late")
    assert late["padding"]["steps"] == 2 and late["padding"]["scheduled"] > 0
    assert len(late["advice_sha256"]) == 64

    def crash(self, input_bits):
        raise RuntimeError("emission failed")

    monkeypatch.setattr(Compiler, "_check_inputs", crash)
    assert run("crash", reason="RuntimeError")["padding"] == late["padding"]


def test_replay_writes_a_launch_stream_that_align_reproduces_with_no_engine(toy, tmp_path: Path) -> None:
    record(toy, tmp_path / "out", tmp_path / "store", "1x1x2,1x1x3/2")
    assert R.main(["replay", "--store", str(tmp_path / "store"), "--checkpoint", str(toy["checkpoint"]), "--out",
                   str(tmp_path / "replay")]) == 0
    replayed = json.loads((tmp_path / "replay" / "replay.json").read_text())["epochs"]
    assert [r["pass"] for r in replayed] == [True, True] and all(r["aligned"]["ratio"] == 1.0 for r in replayed)
    assert all(m["pass"] for r in replayed for m in r["materialize"])
    assert ["engine_init_s" in r["timings"] for r in replayed] == [True, False]
    for r in replayed:
        times = r["timings"]
        assert {"reclose_s", "replay_and_align_s", "materialize_s"} <= times.keys()
        assert all(t >= 0 for t in times.values()) and sum(times.values()) <= r["seconds"] + 0.051
    R.posted(tmp_path / "store", tmp_path / "posted")
    for r in replayed:
        stream = tmp_path / "posted" / "launches" / f"{r['epoch']}.jsonl"
        assert R.main(["align", "--launches", str(stream), "--store", str(tmp_path / "posted"), "--out",
                       str(tmp_path / "align")]) == 0
        (again,) = json.loads((tmp_path / "align" / "align.json").read_text())["epochs"]
        assert again["aligned"] == r["aligned"]
        archive = stream.with_suffix(".jsonl.gz")
        archive.write_bytes(gzip.compress(stream.read_bytes()))
        assert R.main(["align", "--plans-only", "--launches", str(archive), "--store", str(tmp_path / "posted"),
                       "--out", str(tmp_path / "plans")]) == 0
        (plans,) = json.loads((tmp_path / "plans" / "align.json").read_text())["epochs"]
        assert plans["plans_only"] and plans["aligned"] == again["aligned"]


def test_replay_can_publish_close_from_the_same_compiled_epoch(toy, tmp_path, monkeypatch):
    """Exercise every block, including applications. A second compiler pass must buy no extra evidence."""
    from verity_vllm.adapter import Epoch

    store = tmp_path / "store"
    assert record(toy, tmp_path / "out", store, "1x1x2/2,1x1x3/2", warmup=True)[0] == 0
    args = ["--store", str(store)]
    replay = ["replay", *args, "--checkpoint", str(toy["checkpoint"]), "--blocks", "all", "--resume-every", "2"]
    assert R.main(["close", *args, "--out", str(tmp_path / "close")]) == 0
    values = []
    materialize = Epoch.materialize_io

    def observe_values(epoch, blocks):
        result = materialize(epoch, blocks)
        for block, pair in result.items():
            values.append((block, tuple({k: (v.dtype, v.shape, v.tobytes()) for k, v in side.items()} for side in pair)))
        return result

    monkeypatch.setattr(Epoch, "materialize_io", observe_values)
    assert R.main([*replay, "--out", str(tmp_path / "replay")]) == 0
    expected, values = values, []

    # A stale close cannot decide a new run.
    (store / "close.json").write_text("{}")
    ended, engines = [], []
    original, engine = Epoch.end_epoch, R.second_engine

    def observe(epoch):
        gc.collect()
        assert not any(ref() is not None for ref in ended)
        ended.append(weakref.ref(epoch))
        return original(epoch)

    def count(*args):
        engines.append(1)
        return engine(*args)

    monkeypatch.setattr(Epoch, "end_epoch", observe)
    monkeypatch.setattr(R, "second_engine", count)
    both = tmp_path / "combined"
    assert R.main([*replay, "--out", str(both / "replay"), "--close-out", str(both / "close")]) == 0
    assert len(ended) == 2 and len(engines) == 1
    assert expected and values == expected

    def comparable(doc):
        doc.pop("compile_s", None)
        for item in doc["epochs"]:
            item.pop("seconds")
            item.pop("timings", None)
            item.pop("launches", None)
            for block in item.get("materialize", ()):
                block.pop("seconds")
        return doc

    for phase in ("close", "replay"):
        path = Path(phase) / f"{phase}.json"
        actual = json.loads((both / path).read_text())
        assert actual == json.loads((store / path.name).read_text())
        if phase == "replay":
            assert all("reclose_s" not in r["timings"] and len(r["materialize"]) > 2 for r in actual["epochs"])
        assert comparable(actual) == comparable(json.loads((tmp_path / path).read_text()))


@pytest.mark.parametrize("reason", ["advice-too-long", "advice-malformed"])
def test_combined_close_refusal_never_counts_as_replay(toy, tmp_path, monkeypatch, reason):
    from verity_vllm.adapter import Epoch
    from verity_vllm.errors import Refused

    store = tmp_path / "store"
    assert record(toy, tmp_path / "out", store, "1x1x2,1x1x3")[0] == 0
    original = Epoch.end_epoch
    opened = []

    def limited(epoch):
        opened.append(1)
        if len(opened) == 1:
            raise Refused(reason, "test refusal")
        return original(epoch)

    monkeypatch.setattr(Epoch, "end_epoch", limited)
    assert R.main(["replay", "--store", str(store), "--checkpoint", str(toy["checkpoint"]),
                   "--out", str(tmp_path / "replay"), "--close-out", str(tmp_path / "close")]) == 1
    closed = json.loads((tmp_path / "close/close.json").read_text())["epochs"]
    replayed = json.loads((tmp_path / "replay/replay.json").read_text())["epochs"]
    assert [r["pass"] for r in closed] == [False, True]
    assert replayed[0]["reason"] == closed[0]["reason"] == reason
    assert replayed[0]["pass"] is None and "aligned" not in replayed[0]
    if reason == "advice-too-long":
        assert replayed[1]["pass"] and replayed[1]["aligned"]["ratio"] == 1.0
    else:
        assert replayed[1]["pass"] is None and "aligned" not in replayed[1]


def test_align_from_a_stream_names_a_wrong_signature_as_the_replay_does(toy, tmp_path: Path, monkeypatch) -> None:
    """A kernel `Signature` the stream's launch does not show diverges at that launch, from the file as in process: so
    a wrong signature is fixed and checked again with no engine."""
    record(toy, tmp_path / "out", tmp_path / "store", "1x1x2")
    R.main(["replay", "--store", str(tmp_path / "store"), "--checkpoint", str(toy["checkpoint"]), "--out",
            str(tmp_path / "replay")])
    wrong = E.extensions(True, {("rmsnorm", "bfloat16"): (2,)})
    monkeypatch.setattr(R, "registries", lambda: wrong)
    assert R.main(["align", "--launches", str(tmp_path / "replay" / "launches" / "0.jsonl"), "--store",
                   str(tmp_path / "store"), "--out", str(tmp_path / "align")]) == 1
    (got,) = json.loads((tmp_path / "align" / "align.json").read_text())["epochs"]
    assert got["reason"] == "launch-diverged" and "grid () where the plan names (2,)" in got["detail"]
    assert got["aligned"]["first_divergence"]["divergence_kind"] == "signature"


def test_figures_put_each_workloads_phases_together(toy, tmp_path: Path) -> None:
    store = tmp_path / "store"
    _, recorded = record(toy, tmp_path / "out", store, "1x1x2", warmup=True)
    R.main(["plain", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]), "--workloads", "1x1x2",
            "--out", str(tmp_path / "plain")])
    R.main(["close", "--store", str(store), "--out", str(tmp_path / "close")])
    R.main(["replay", "--store", str(store), "--checkpoint", str(toy["checkpoint"]), "--out", str(tmp_path / "r")])
    closed = json.loads((tmp_path / "close/close.json").read_text())["epochs"]
    replay = json.loads((tmp_path / "r/replay.json").read_text())["epochs"]
    posted = tmp_path / "out/store"
    assert R.replay_evidence(recorded["workloads"], closed, replay, 1, store=posted) is None
    advice = posted / str(closed[0]["epoch"]) / "advice"
    advice.write_bytes(advice.read_bytes() + b"\n")
    assert "posted advice" in R.replay_evidence(recorded["workloads"], closed, replay, 1, store=posted)
    assert R.main(["figures", "--store", str(store), "--plain", str(tmp_path / "plain" / "plain.json"), "--out",
                   str(tmp_path)]) == 0
    got = json.loads((tmp_path / "result.json").read_text())["1x1x2@1/256"]
    (trial,) = got["trials"]
    assert "recording_throughput_ratio" not in got and "recording_throughput_ratio" not in trial
    assert "need equal numbers of repeats and at least two per arm" in got["recording_excluded"]
    assert (trial.pop("outputs_equal"), trial.pop("first_output_mismatch")) == (True, None)
    assert set(trial) == {"aligned_launches_ratio", "prechecked_calls_ratio", "program_bytes"} and \
        trial["aligned_launches_ratio"] == 1.0
    R.main(["plain", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]), "--workloads", "1x1x2",
            "--seed", "1", "--out", str(tmp_path / "other")])
    assert R.main(["figures", "--store", str(store), "--plain", str(tmp_path / "other" / "plain.json"), "--out",
                   str(tmp_path / "refused")]) == 1


def test_the_settings_arm_arms_the_pins_and_runs_no_recorder(toy, tmp_path: Path) -> None:
    from verity_vllm.recorder.arming import REPLAY

    served = ["--configuration", "toy", "--checkpoint", str(toy["checkpoint"]), "--workloads", "1x1x2"]
    assert R.main(["plain", *served, "--out", str(tmp_path / "plain")]) == 0
    assert R.main(["settings", *served, "--out", str(tmp_path / "settings")]) == 0
    assert [(ENV in e.env, REPLAY in e.env) for e in toy["launched"]] == [(False, False), (False, True)]
    assert R.main(["figures", "--plain", str(tmp_path / "plain" / "plain.json"), "--settings",
                   str(tmp_path / "settings" / "settings.json"), "--out", str(tmp_path)]) == 0
    (trial,) = json.loads((tmp_path / "result.json").read_text())["1x1x2@1/256"]["trials"]
    assert set(trial) == {"settings_outputs_equal", "settings_first_output_mismatch"} and \
        trial["settings_outputs_equal"]
    m = R.measure("toy", {**R.PARAMETERS, "arm": "settings", "checkpoint": str(toy["checkpoint"]), "dataset": "1x1x2",
                          "passes": 1}, tmp_path / "measured")
    assert m.guard.held and m.guard.checked.endswith("1 of 1 passes' outputs are stock's"), m.guard


def test_the_benchmark_interleaves_stock_the_arm_and_the_control_and_records_each_pass_as_its_own_epoch(
        toy, tmp_path: Path) -> None:
    m = R.measure("toy", {**R.PARAMETERS, "checkpoint": str(toy["checkpoint"]), "dataset": "1x1x2", "passes": 2},
                  tmp_path)
    assert m.guard.held, m.guard
    assert {k: len(v) for k, v in m.samples.items()} == {"throughput_ratio": 2, "latency_p90_ratio": 2}
    assert [ENV in e.env for e in toy["launched"]] == [False, True, False, True, False, False]
    recorded = [r["epoch"] for r in json.loads((tmp_path / "store" / "record.json").read_text())["workloads"]]
    assert len(recorded) == 2 and [r["epoch"] for r in json.loads((tmp_path / "close" / "close.json").read_text())[
        "epochs"]] == recorded
    parts = json.loads((tmp_path / "parts.json").read_text())
    assert {k: len(v) for k, v in parts.items()} == {"stock": 2, "recording": 2, "control": 2}
    assert all(s["wall_s"] > 0 for s in parts["recording"])
    assert "stock against stock" in m.guard.checked
    assert m.dataset.startswith("generated:token-requests/v1:seed=0:")


def test_the_stock_arm_is_stock_against_stock_and_records_nothing(toy, tmp_path: Path) -> None:
    m = R.measure("toy", {**R.PARAMETERS, "arm": "stock", "checkpoint": str(toy["checkpoint"]), "dataset": "1x1x2",
                          "passes": 1}, tmp_path)
    assert m.guard.held and m.guard.checked.startswith("every pass served by every run"), m.guard
    assert len(toy["launched"]) == 2 and not any(ENV in e.env for e in toy["launched"])
    assert not (tmp_path / "store").exists() and not (tmp_path / "close").exists()


def in_process(toy: dict[str, Any]) -> Any:
    """session.py's phase runner calling benchmark.py's main in this process, on the simulated vLLM."""
    def run(argv: list[str], log: Path, seconds: float, env: dict[str, str]) -> int:
        assert Path(argv[1]).name == "benchmark.py", argv
        return R.main(argv[2:])
    return run


def test_two_jobs_share_a_work_directory_each_its_own_record(toy, tmp_path: Path, monkeypatch) -> None:
    """Two jobs on one WORK: each records into its own name and closes and replays its own; a third job with no
    record phase replays the one RECORD names."""
    monkeypatch.setattr(F, "RUN", in_process(toy))
    monkeypatch.setattr(F, "benchmark", lambda: R)
    work = tmp_path / "work"
    (work / "checkpoints").mkdir(parents=True)
    (work / "checkpoints" / "toy").symlink_to(toy["checkpoint"])
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)

    def job(name: str, phases: list[str], record: str | None = None) -> dict:
        j = F.Job(out=tmp_path / name, scratch=tmp_path / f"scratch-{name}", work=work, name=name, configuration="toy",
                  phases=phases, workloads="1x1x2", blocks="0", record=record)
        (tmp_path / name).mkdir()
        j({})
        return json.loads((tmp_path / name / "summary.json").read_text())

    one = job("r1", ["record", "close", "replay"])
    two = job("r2", ["record", "close", "replay"])
    for s, name in ((one, "r1"), (two, "r2")):
        assert s["ok"], s
        assert s["phases"][0]["left"] == [str(work / "records" / name / "store")]
        assert s["phases"][1]["items"][0]["epoch"] == 1
    third = job("r3", ["close", "replay"], record="r1")
    assert third["ok"] and json.loads((tmp_path / "r3" / "close" / "close.json").read_text())["store"] == \
        str(work / "records" / "r1" / "store")
    unmet = job("r4", ["replay"], record="no-such")
    assert unmet["phases"][0]["reason"] == "unmet" and "RECORD=no-such" in unmet["phases"][0]["detail"]


def test_a_second_engine_that_does_not_build_is_tried_once_and_names_its_refusal_for_every_epoch(
        toy, tmp_path: Path, monkeypatch) -> None:
    from verity_vllm.errors import Refused

    tried: list[int] = []

    def refuse(*a: Any) -> Any:
        tried.append(1)
        raise Refused("pin-missing", "rank 0: canonical-dsa-topk not armed in the replay")
    monkeypatch.setattr(R, "second_engine", refuse)
    record(toy, tmp_path / "out", tmp_path / "store", "1x1x2,1x1x3")
    assert R.main(["replay", "--store", str(tmp_path / "store"), "--checkpoint", str(toy["checkpoint"]), "--out",
                   str(tmp_path / "replay")]) == 1
    rows = json.loads((tmp_path / "replay" / "replay.json").read_text())["epochs"]
    assert tried == [1] and [(r["epoch"], r["reason"]) for r in rows] == [(0, "pin-missing"), (1, "pin-missing")]


def test_close_and_replay_of_a_store_with_no_closed_epoch_fail(toy, tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir()
    (store / "record.json").write_text(json.dumps({"configuration": "toy", "workloads": []}))
    assert R.main(["close", "--store", str(store), "--out", str(tmp_path / "close")]) == 1
    assert R.main(["replay", "--store", str(store), "--checkpoint", str(toy["checkpoint"]), "--out",
                   str(tmp_path / "replay")]) == 1
    record(toy, tmp_path / "out", tmp_path / "recorded", "1x1x2")
    assert R.main(["replay", "--store", str(tmp_path / "recorded"), "--checkpoint", str(toy["checkpoint"]), "--epochs",
                   "7", "--out", str(tmp_path / "none")]) == 1


@pytest.mark.parametrize("rate", [0.0, 500.0])
def test_warmup_and_repeats_can_isolate_prefixes_across_arms(toy: dict, tmp_path: Path, rate: float,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    from benchmarks.serving.traffic import Traffic, workloads

    posted, fingerprints = [], []
    original = R.drive

    def capture(server, requests, concurrency, arrivals, *, window=None):
        posted.append(requests)
        original_bodies = [{k: v for k, v in r.items() if k != "cache_salt"} for r in requests]
        fingerprints.append(R.request_digest(original_bodies, arrivals))
        return original(server, requests, concurrency, arrivals, window=window)

    monkeypatch.setattr(R, "drive", capture)
    trial = R.ServingTrial(configuration="toy", checkpoint=toy["checkpoint"], workloads="2x2x1,2x2x1",
                           prefix_policy="isolated", rate=rate, timing_seed=42)
    preview = Traffic(model="", vocabulary=R.vocab(trial.checkpoint), prefix_policy="isolated", rate=rate,
                      timing_seed=42).preview(workloads(trial.workloads), None, warmup=True)
    for phase in ("plain", "settings", "record"):
        out = tmp_path / phase
        assert R.main(trial.command(phase, out, store=tmp_path / "store")) == 0
        doc = json.loads((out / f"{phase}.json").read_text())
        for planned, observed in zip(preview, doc["workloads"], strict=True):
            assert all(observed[k] == v for k, v in planned.items() if k.endswith("_sha256"))
        assert doc["provenance"]["prefix_policy"] == "isolated"
        assert doc["provenance"]["traffic"] == {"rate": rate, "timing_seed": 42}
        assert all(("http_p90_s" in row["served"]) == bool(rate) for row in doc["workloads"])
        assert [r["repeat"] for r in doc["workloads"]] == [0, 1]
        for key, expected in zip(("warmup", "requests"), fingerprints[-4:-2], strict=True):
            assert {r[f"{key}_before_isolation_sha256"] for r in doc["workloads"]} == {expected}
            assert len({r[f"{key}_sha256"] for r in doc["workloads"]}) == 2
    assert len(posted) == 12 and posted[:4] == posted[4:8] == posted[8:]
    assert len({batch[0]["cache_salt"] for batch in posted}) == 4
    salts = {json.loads(p.read_text()) for p in (tmp_path / "store").glob("*/sampling/*.salt")}
    assert salts == {batch[0]["cache_salt"] for batch in posted}
    public = tmp_path / "record/store"
    assert not list(public.rglob("*.salt"))
    assert all(salt.encode() not in p.read_bytes() for salt in salts for p in public.glob("*/advice"))
    assert all(batch[0]["cache_salt"] == batch[1]["cache_salt"] for batch in posted)
    assert [r["prompt"] for r in posted[1]] == [r["prompt"] for r in posted[3]]


def test_capture_defers_emission_and_alignment_and_preserves_the_store(toy, tmp_path: Path, monkeypatch) -> None:
    from verity_vllm.adapter import Epoch

    store, out = tmp_path / "store", tmp_path / "capture"
    rc, recorded = record(toy, tmp_path / "record", store, "1x1x3/2,1x1x2", warmup=True)
    assert rc == 0
    snapshot = {p: p.read_bytes() for p in store.rglob("*") if p.is_file()}
    args = ["capture", "--store", str(store), "--checkpoint", str(toy["checkpoint"]), "--out", str(out)]
    with monkeypatch.context() as m:
        def unexpected(*args):
            pytest.fail("capture must leave verification and materialization to separate phases")
        m.setattr(Epoch, "end_epoch", unexpected)
        m.setattr(R, "alignment", unexpected)
        m.setattr(R, "materialize", unexpected)
        assert R.main(args) == 0
    assert {p: p.read_bytes() for p in store.rglob("*") if p.is_file()} == snapshot
    assert not (out / "replay.json").exists()
    doc = json.loads((out / "capture.json").read_text())
    assert doc["capture_only"] and [r["epoch"] for r in doc["epochs"]] == [r["epoch"] for r in recorded["workloads"]]
    for r in doc["epochs"]:
        assert r["captured_steps"] > 0 and "aligned" not in r and "materialize" not in r
        assert {"planning_s", "capture_s"} <= r["timings"].keys()
        stream = out / "launches" / f"{r['epoch']}.jsonl"
        assert R.main(["align", "--store", str(store), "--launches", str(stream), "--out", str(tmp_path / "check")]) == 0
        checked = json.loads((tmp_path / "check/align.json").read_text())["epochs"][0]["aligned"]
        assert checked["steps_tokens_equal"] == checked["steps"] == r["captured_steps"]
        assert checked["aligned"] == checked["planned"] > 0
    with pytest.raises(ValueError, match="fresh output"):
        R.main(args)


def test_capture_keeps_the_trace_but_fails_a_missing_retained_read(toy, tmp_path: Path, monkeypatch) -> None:
    from verity_vllm.errors import Refused

    store, out = tmp_path / "store", tmp_path / "capture"
    assert record(toy, tmp_path / "record", store, "1x1x2")[0] == 0

    def missing(*args):
        raise Refused("values-unavailable", "absent sampler")

    monkeypatch.setattr(E.Second, "read", missing)
    args = ["capture", "--store", str(store), "--checkpoint", str(toy["checkpoint"]), "--out", str(out)]
    for command in ("capture", "replay"):
        for selection in ("0,9", "0,0"):
            assert R.main([command, *args[1:], "--epochs", selection]) == 1
            assert not (out / "launches").exists()
    assert R.main(args) == 1
    row = json.loads((out / "capture.json").read_text())["epochs"][0]
    assert not row["pass"] and row["reason"] == "values-unavailable"
    assert "absent sampler" in (out / "launches/0.jsonl").read_text()


def test_observed_identity_and_matched_schedule(toy, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("verity_measure.result.gpus", lambda: (("Toy GPU",), "test-driver"))
    args = ["--configuration", "toy", "--checkpoint", str(toy["checkpoint"]), "--workloads", "1x1x2,1x1x3/2"]
    assert R.main(["plain", *args, "--out", str(tmp_path / "plain"), "--warmup"]) == 0
    plain = json.loads((tmp_path / "plain/plain.json").read_text())
    rc, recorded = record(toy, tmp_path / "record", tmp_path / "store", args[-1], warmup=True)
    assert rc == 0
    identity = plain["provenance"]
    assert identity == recorded["provenance"]
    assert identity["inventory"] == {"devices": ["Toy GPU"], "driver": "test-driver"}
    assert identity["installed"]["vllm"] == E.BUILD and identity["layers"] == 1
    for doc in (plain, recorded):
        assert "model" not in doc["launch"]["arguments"]
        assert [r["engine"] for r in doc["workloads"]] == [0, 1]
    for a, b in zip(plain["workloads"], recorded["workloads"], strict=True):
        for key in ("requests_sha256", "warmup_sha256"):
            assert len(a[key]) == 64 and a[key] == b[key]


def test_request_digest_tracks_order_and_payload_only() -> None:
    one = {"model": "/root/a", "prompt": [9], "max_tokens": 2}
    two = {"prompt": [1]}
    digest = R.request_digest([one, two])
    assert digest == R.request_digest([{"max_tokens": 2, "prompt": [9], "model": "/b"}, two])
    assert digest != R.request_digest([two, one])
    assert digest != R.request_digest([one | {"prompt": [8]}, two])


def test_changed_config_refused_before_startup(toy, tmp_path: Path) -> None:
    config = toy["checkpoint"] / "config.json"
    config.write_bytes(config.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checkpoint config"):
        record(toy, tmp_path / "record", tmp_path / "store", "1x1x2")
    assert not toy["launched"]


def test_record_rejects_changed_http_token_even_at_equal_length(toy, tmp_path: Path, monkeypatch) -> None:
    original = Simulated.post

    def changed(self, body):
        result = original(self, body)
        result["choices"][0]["token_ids"][0] ^= 1
        return result

    monkeypatch.setattr(Simulated, "post", changed)
    rc, doc = record(toy, tmp_path / "record", tmp_path / "store", "1x1x2")
    row, = doc["workloads"]
    assert rc == 1 and row["reason"] == "emission-mismatch"
    assert row["served"]["output_tokens"] == 2 and "recorded_requests" not in row
    assert "differs from emitted IDs" in row["detail"]


def test_interleaved_streaming_drives_stock_record_control_and_replays(toy, tmp_path, monkeypatch) -> None:
    from benchmarks.serving.streaming import completion

    original = Simulated.post

    def stream(self, body, *, window=None):
        assert body["stream"] and body["return_token_ids"] and body["stream_options"] == {"include_usage": True}
        response = original(self, body)
        ids = response["choices"][0]["token_ids"]
        events = [{"choices": [{"index": 0, "token_ids": [t],
                                "finish_reason": "length" if i + 1 == len(ids) else None}]}
                  for i, t in enumerate(ids)]
        events.append({"choices": [], "usage": response["usage"]})
        return completion([b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"], window=window)

    monkeypatch.setattr(Simulated, "post", stream)
    measured = R.measure("toy", {**R.PARAMETERS, "checkpoint": str(toy["checkpoint"]), "dataset": "2x2x3",
                                 "concurrency": 1, "response_mode": "stream", "passes": 2,
                                 "timing": "rate", "rate": 100., "window": "0:0.025"}, tmp_path)
    assert measured.guard.held, measured.guard
    parts = json.loads((tmp_path / "parts.json").read_text())
    assert set(parts) == {"stock", "recording", "control"}
    for rows in parts.values():
        assert len(rows) == 2
        for row in rows:
            assert row["window_arrivals"] == 1 and row["window_cohort_tokens"] == 3
            assert row["window_completed"] + row["window_outstanding_end"] == 1
            assert row["token_chunks"] == 6 and row["tpot_requests"] == 2
            assert 0 < row["ttft_p95_s"] <= row["wall_s"] and row["tpot_p95_s"] >= 0


def test_window_longer_than_traffic_refused_before_server_start(toy, tmp_path):
    trial = R.ServingTrial(configuration="toy", checkpoint=toy["checkpoint"], workloads="2x2x3",
                           response_mode="stream", rate=100, window="0:10")
    with pytest.raises(ValueError, match="arrivals"):
        R.main(trial.command("plain", tmp_path / "plain"))
    assert not toy["launched"]


def test_default_stock_batching_applies_to_both_controls_only(toy, tmp_path, monkeypatch):
    engine = {"tensor_parallel_size": 1, "max_num_seqs": 8, "max_num_batched_tokens": 64,
              "num_gpu_blocks_override": 32, "block_size": 16, "max_model_len": 128}
    monkeypatch.setattr(R, "setup", lambda name, ck: (toy["c"], {"model": str(ck), **engine}))
    measured = R.measure("toy", {**R.PARAMETERS, "checkpoint": str(toy["checkpoint"]), "dataset": "1x1x2",
                                 "passes": 1, "stock_scheduler": "default"}, tmp_path)
    assert measured.guard.held
    for run, phase in (("stock", "plain"), ("control", "plain"), ("recording", "record")):
        doc = json.loads((tmp_path / f"{run}-0/{phase}.json").read_text())
        assert doc["provenance"]["stock_scheduler"] == "default"
        assert doc["provenance"]["engine"] == engine
        excluded = {"max_num_seqs", "max_num_batched_tokens"} if phase == "plain" else set()
        assert doc["launch"]["arguments"] == {k: v for k, v in engine.items() if k not in excluded}


def test_optional_server_metrics_flags_match_across_arms(toy, tmp_path, monkeypatch):
    original = R.launch
    observed = []

    def capture(arguments, *args):
        observed.append(R.flags(arguments))
        return original(arguments, *args)

    monkeypatch.setattr(R, "launch", capture)
    trial = R.ServingTrial(configuration="toy", checkpoint=toy["checkpoint"], workloads="1x1x2", server_metrics="on")
    for phase in ("plain", "settings", "record"):
        assert R.main(trial.command(phase, tmp_path / phase, store=tmp_path / "store")) == 0
        doc = json.loads((tmp_path / phase / f"{phase}.json").read_text())
        assert doc["provenance"]["server_metrics"] == "on"
        assert doc["launch"]["diagnostics"] == {"enable_prompt_tokens_details": True, "enable_per_request_metrics": True}
        assert {"--enable-prompt-tokens-details", "--enable-per-request-metrics"} <= set(observed[-1])


def test_interruption_before_startup_preserves_grouped_plan(toy, tmp_path, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(R, "launch", interrupt)
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        record(toy, out, tmp_path / "store", "1x1x2,1x1x4/2,1x1x2")
    doc = json.loads((out / "record.json").read_text())
    assert doc["workloads"] == []
    assert doc["provenance"]["workload_plan"] == [["1x1x2@1/256", "1x1x2@1/256"], ["1x1x4@1/2"]]


@pytest.mark.parametrize("field", ["outputs", "requests_sha256", "warmup_sha256"])
def test_interleaved_matching_arms_cannot_hide_drift_across_passes(toy, tmp_path, monkeypatch, field):
    original = R.main

    def alter(argv):
        rc = original(argv)
        directory = Path(argv[argv.index("--out") + 1])
        if directory.name.endswith("-1"):
            path = directory / "plain.json"
            doc = json.loads(path.read_text())
            row = doc["workloads"][0]
            row[field] = ["tokens:" + "f" * 64] if field == "outputs" else "f" * 64
            path.write_text(json.dumps(doc))
        return rc

    monkeypatch.setattr(R, "main", alter)
    result = R.measure("toy", {**R.PARAMETERS, "arm": "stock", "checkpoint": str(toy["checkpoint"]),
                                "dataset": "1x1x2", "passes": 2}, tmp_path)
    assert not result.guard.held and "repeat" in result.guard.checked
    assert not any(result.samples.values())


def test_session_rejects_replay_when_the_published_close_plan_disagrees(toy, tmp_path, monkeypatch):
    run = in_process(toy)

    def change_plan(argv, log, seconds, env):
        rc = run(argv, log, seconds, env)
        if argv[2] == "close":
            path = Path(argv[argv.index("--out") + 1]) / "close.json"
            doc = json.loads(path.read_text())
            doc["epochs"][0]["launch_plan"][0]["by_rank"][0] += 1
            path.write_text(json.dumps(doc))
        return rc

    monkeypatch.setattr(F, "RUN", change_plan)
    monkeypatch.setattr(F, "benchmark", lambda: R)
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    job = F.Job(out=tmp_path, scratch=tmp_path / "scratch", work=None, name="check", configuration="toy",
                phases=["record", "close", "replay"], workloads="1x1x2", blocks="0", checkpoint=toy["checkpoint"])
    assert job({}) == 1
    replay = job.rows["replay"]
    assert replay["reason"] == "no-evidence" and "differs from close plan" in replay["detail"]
    assert replay["items"][0]["pass"] is True


@pytest.mark.parametrize(("phase", "code"), [("boundary", "boundary-close-failed"),
                                               ("read", "emission-check-failed")])
def test_record_failure_after_complete_response_keeps_a_stable_reason(toy, tmp_path, monkeypatch, phase, code):
    def fail(*args):
        raise OSError("fixture error")

    if phase == "boundary":
        monkeypatch.setattr(R, "served_close", fail)
    else:
        monkeypatch.setattr(R.emissions, "bind", fail)
    rc, doc = record(toy, tmp_path / "record", tmp_path / "store", "1x1x2", warmup=False)
    row, = doc["workloads"]
    assert rc == 1 and row["served"]["output_tokens"] == 2
    assert row["reason"] == code and "fixture error" in row["detail"]


@pytest.mark.parametrize("completed", [0, 1])
def test_replay_crash_keeps_only_observed_ranks_and_full_plan(toy, tmp_path, monkeypatch, completed):
    store = tmp_path / "store"
    assert record(toy, tmp_path / "out", store, "1x1x3")[0] == 0
    assert R.main(["close", "--store", str(store), "--out", str(tmp_path / "close")]) == 0
    plan = json.loads((store / "close.json").read_text())["epochs"][0]["launch_plan"]
    step = E.Second.step

    def crash(engine, *args):
        if len(engine.steps) == completed:
            raise RuntimeError("simulated failure")
        return step(engine, *args)

    monkeypatch.setattr(E.Second, "step", crash)
    assert R.main(["replay", "--store", str(store), "--checkpoint", str(toy["checkpoint"]),
                   "--out", str(tmp_path / "r")]) == 1
    epoch = json.loads((store / "replay.json").read_text())["epochs"][0]
    assert epoch["pass"] is False and epoch["reason"] == "replay-stream-runtime-error"
    assert "materialize" not in epoch
    got = epoch["aligned"]
    assert got["incomplete"] and got["ratio"] is None
    assert got["steps"] == len(plan) > completed
    assert got["planned"] == sum(sum(s["by_rank"]) for s in plan)
    assert got["steps_tokens_equal"] == len(got["rows"]) == completed
    assert got["aligned"] == (sum(plan[0]["by_rank"]) if completed else None)


@pytest.mark.parametrize("fault", ["missing-last", "different-block", "offset-counts", "disagree-on-emissions"])
def test_standalone_alignment_checks_every_planned_step(monkeypatch, fault):
    """A complete set of ranks for the observed steps alone is insufficient."""
    from verity_vllm import adapter as A

    def observed(epoch):
        for step in range(1 if fault == "missing-last" else 2):
            block = 0 if fault == "different-block" else step
            count = (2, 4)[step] if fault == "offset-counts" else 3
            for rank in range(8):
                tokens = 2 if fault == "disagree-on-emissions" and rank == 7 else 1
                yield A.Aligned(replay_block=block, step=step, rank=rank, planned=count, aligned=count,
                                reason=None, detail=None, tokens=True, served_tokens=tokens)

    monkeypatch.setattr(A, "iter_aligned", observed)
    monkeypatch.setattr(A, "planned_launches", lambda epoch: [(s, s, (3,) * 8) for s in range(2)])
    got, failure = R.alignment(None, 8)
    assert failure and failure[0] == "no-evidence"
    assert got["incomplete"] and got["ratio"] is None
    assert got["planned"] == 48 and got["steps"] == 2
    if fault == "missing-last":
        assert got["steps_tokens_equal"] == 1 and got["aligned"] == 24


def test_interrupted_tp8_step_does_not_count_as_equal(monkeypatch):
    from verity_vllm import adapter as A

    def interrupted(epoch):
        for rank in range(7):
            yield A.Aligned(replay_block=0, step=0, rank=rank, planned=3, aligned=3, reason=None,
                            detail=None, tokens=True, served_tokens=1)
        raise KeyError("missing private detail")

    monkeypatch.setattr(A, "iter_aligned", interrupted)
    monkeypatch.setattr(A, "planned_launches", lambda epoch: [(0, 0, (3,) * 8)])
    got, failure = R.alignment(None, 8)
    assert failure[0] == "replay-key-error"
    assert got["steps_tokens_equal"] == 0 and got["steps"] == 1
    assert got["aligned"] == 21 and got["planned"] == 24 and got["ratio"] is None
    assert len(got["rows"]) == 7


def test_rate_plan_keeps_one_engine_per_arm_and_distinct_repeats(toy, tmp_path):
    trial = R.ServingTrial(configuration="toy", checkpoint=toy["checkpoint"], workloads=",".join(["2x2x1"] * 4),
                           rates="500,1000,500,1000", prefix_policy="isolated", timing_seed=42)
    for arm in ("plain", "settings", "record"):
        out = tmp_path / arm
        assert R.main(trial.command(arm, out, store=tmp_path / "store")) == 0
        doc = json.loads((out / f"{arm}.json").read_text())
        rows = doc["workloads"]
        assert doc["provenance"]["traffic"] == {"rates": [500, 1000, 500, 1000], "timing_seed": 42}
        assert [r["repeat"] for r in rows] == [0, 0, 1, 1]
        assert [r["name"] for r in rows] == ["2x2x1@2/256~500.0", "2x2x1@2/256~1000.0"] * 2
        assert len({r["requests_sha256"] for r in rows}) == 4
        assert len({r["requests_before_isolation_sha256"] for r in rows}) == 2
        assert rows[0]["served"]["last_arrival_s"] == 2 * rows[1]["served"]["last_arrival_s"] > 0
    assert len(toy["launched"]) == 3


@pytest.mark.parametrize("rates,rate", [("1", 0), ("1,2", 1), ("nan,2", 0), ("1,inf", 0), ("1,0", 0)])
def test_invalid_rate_plan_never_starts_an_engine(tmp_path, rates, rate):
    with pytest.raises(ValueError):
        R.ServingTrial(configuration="toy", checkpoint=tmp_path, workloads="2x2x1,2x2x1", rates=rates, rate=rate)


def test_replay_reason_exposes_only_allowlisted_subsystem(monkeypatch):
    monkeypatch.setitem(globals(), "__name__", "vllm.private.model")
    with pytest.raises(RuntimeError) as error:
        raise RuntimeError("private detail")
    reason, detail = R.replay_error(error.value)
    assert reason == "replay-vllm-runtime-error"
    assert "private detail" in detail
    monkeypatch.setitem(globals(), "__name__", "vllm_private")
    assert R.replay_error(error.value)[0] == "replay-runtime-error"


def test_hook_control_uses_one_warm_engine_and_replays_only_recorded_trials(toy, tmp_path):
    store, out = tmp_path / "store", tmp_path / "out"
    assert R.main(["record", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]),
                   "--store", str(store), "--out", str(out), "--prefix-policy", "isolated",
                   "--hook-control", "--workloads", "1x1x2,1x1x2"]) == 0
    doc = json.loads((out / "record.json").read_text())
    assert len(toy["launched"]) == 1
    assert doc["warmups"] == [0, 2]
    assert [r["epoch"] for r in doc["workloads"]] == [1, 3]
    assert len(doc["trace_over_hook_control"]["1x1x2@1/256"]["pairs"]) == 2
    assert all("epoch" not in row for row in doc["hook_control"])
    before, after = doc["hook_control"], doc["workloads"]
    assert all(r["warmup_close_s"] >= 0 and r["boundary_tokens"] == 1 for r in after)
    for change in ({"served": None}, {"outputs": ["tokens:" + "0" * 64]}, {"recorded_requests": []},
                   {"requests_sha256": before[0]["requests_sha256"]}, {"warmup_before_isolation_sha256": None}):
        bad = [after[0] | change, after[1]]
        assert "issues" in R.hook_control.diagnostic(before, bad, doc["provenance"])["1x1x2@1/256"]
    assert "issues" in R.hook_control.diagnostic(before, after[:-1], doc["provenance"])
    assert R.main(["close", "--store", str(store), "--out", str(tmp_path / "close")]) == 0
    assert R.main(["replay", "--store", str(store), "--checkpoint", str(toy["checkpoint"]),
                   "--out", str(tmp_path / "replay")]) == 0
    replayed = json.loads((tmp_path / "replay/replay.json").read_text())["epochs"]
    assert [r["epoch"] for r in replayed] == [1, 3]
    assert all(r["pass"] and r["aligned"]["ratio"] == 1.0 for r in replayed)


def test_premature_recording_aborts_before_timed_capture(toy, tmp_path, monkeypatch):
    original = R.recording
    monkeypatch.setattr(R, "recording", lambda c, store, every, **kw: original(c, store, every))
    store, out = tmp_path / "store", tmp_path / "out"
    assert R.main(["record", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]),
                   "--store", str(store), "--out", str(out), "--prefix-policy", "isolated",
                   "--hook-control", "--workloads", "1x1x1,1x1x1"]) == 1
    doc = json.loads((out / "record.json").read_text())
    assert doc["workloads"][0]["reason"] == "hook-control-failed"
    assert not (store / "start").exists() and "trace_over_hook_control" not in doc


@pytest.mark.parametrize("missing", [False, True])
def test_stock_margin_probe_follows_all_timing_and_preserves_results(toy, tmp_path, monkeypatch, missing):
    original = Simulated.post
    calls = []

    def post(self, body):
        calls.append(body.get("logprobs"))
        result = original(self, body)
        if body.get("logprobs") and not missing:
            choice, = result["choices"]
            token, = choice["token_ids"]
            key = f"token_id:{token}"
            choice["logprobs"] = {"tokens": [key], "token_logprobs": [-1.0],
                                  "top_logprobs": [{key: -1.0, f"token_id:{token + 1}": -1.5}]}
        return result

    monkeypatch.setattr(Simulated, "post", post)
    out = tmp_path / "plain"
    assert R.main(["plain", "--configuration", "toy", "--checkpoint", str(toy["checkpoint"]),
                   "--workloads", "1x1x1,1x1x1", "--out", str(out), "--prefix-policy", "isolated",
                   "--probe-margins"]) == int(missing)
    assert len(toy["launched"]) == 1
    assert calls == [None] * 4 + [2] * (1 if missing else 2)
    doc = json.loads((out / "plain.json").read_text())
    assert len(doc["workloads"]) == 2 and all(r["pass"] for r in doc["workloads"])
    if missing:
        assert doc["margin_probe"] == {"error": "incomplete probe"}
    else:
        observed = doc["margin_probe"]["1x1x1@1/256"]
        assert observed["min_gap"] == observed["max_gap"] == .5
        assert observed["changes_from_first_probe"] == observed["different_from_timed"] == 0


@pytest.mark.parametrize("corrupt", [False, True])
def test_advice_limit_preserves_sibling_replay_without_passing_session(toy, tmp_path, monkeypatch, corrupt):
    from verity_vllm.errors import Refused

    original = R.closing
    opened = []

    @contextlib.contextmanager
    def limited(store, n, configuration, checkpoint, second, *args, **kwargs):
        if second is not R.no_engine:
            opened.append(n)
        if n == 3:
            raise Refused("advice-too-long", "test limit")
        with original(store, n, configuration, checkpoint, second, *args, **kwargs) as closing:
            yield closing

    run = in_process(toy)

    def execute(argv, log, seconds, env):
        rc = run(argv, log, seconds, env)
        if corrupt and argv[2] == "close":
            path = tmp_path / "close/close.json"
            doc = json.loads(path.read_text())
            doc["epochs"][0]["launch_plan"][0]["by_rank"][0] += 1
            path.write_text(json.dumps(doc))
        return rc

    monkeypatch.setattr(R, "closing", limited)
    monkeypatch.setattr(F, "RUN", execute)
    monkeypatch.setattr(F, "benchmark", lambda: R)
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    job = F.Job(out=tmp_path, scratch=tmp_path / "scratch", work=None, name="check", configuration="toy",
                phases=["record", "close", "replay"], workloads="1x1x2,1x1x2,1x1x2", blocks="0",
                checkpoint=toy["checkpoint"])
    assert job({}) == 1 and not job.summary()["ok"]
    assert opened == [1, 5]
    assert job.rows["replay"]["reason"] == ("no-evidence" if corrupt else "partial-close")
    assert job.rows["replay"]["pass"] is False
    rows = json.loads((tmp_path / "replay/replay.json").read_text())["epochs"]
    assert [r["epoch"] for r in rows] == [1, 3, 5]
    assert [r["pass"] for r in rows] == [not corrupt, None, True]
    assert rows[1]["ran"] is False and rows[1]["reason"] == "advice-too-long"
    assert rows[0]["reason"] == ("no-evidence" if corrupt else None)


@pytest.mark.parametrize(("interval", "failure"), [(2, None), (8, "only one replay block"),
                                                   (3, "unexpected replay block")])
def test_resume_requires_each_measured_request_to_cross_a_real_boundary(toy, tmp_path, monkeypatch, interval, failure):
    monkeypatch.setattr(F, "RUN", in_process(toy))
    monkeypatch.setattr(F, "benchmark", lambda: R)
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    # For the negative schedule control the advertised interval differs from the actual recorder's.
    spec = "1x1x4,2x2x4"
    job = F.Job(out=tmp_path, scratch=tmp_path / "scratch", work=None, name="resume", configuration="toy",
                phases=["record", "close", "replay"], workloads=F.traffic.resume_workloads(spec, 2 if interval == 3 else interval),
                blocks="0", resume_every=interval, checkpoint=toy["checkpoint"])
    assert job({}) == int(failure is not None)
    assert len(toy["launched"]) == 1
    items = job.rows["replay"]["items"]
    assert len(items) == 2
    if failure:
        assert items[0]["reason"] == "no-evidence" and failure in items[0]["detail"]
    else:
        assert all(item["pass"] for item in items)
        for item in items:
            assert {r["replay_block"] for r in item["aligned"]["rows"]} >= {0, 1}


@pytest.mark.parametrize("fault", [None, "lost-close", "timeout", "wrong-plan", "bad-json", "decode-batch"])
def test_session_compile_once_keeps_both_verdicts_and_time_boxes(toy, tmp_path, monkeypatch, fault):
    commands = []
    run = in_process(toy)

    def execute(argv, log, seconds, env):
        commands.append((argv[2], seconds))
        if argv[2] == "replay" and fault == "timeout":
            return None
        rc = run(argv, log, seconds, env)
        if argv[2] == "replay":
            path = tmp_path / "close/close.json"
            if fault == "lost-close":
                path.unlink()
            elif fault == "bad-json":
                doc = json.loads(path.read_text())
                path.write_text("{")
                (Path(doc["store"]) / "close.json").write_text("{")
            elif fault == "wrong-plan":
                doc = json.loads(path.read_text())
                doc["epochs"][0]["launch_plan"][0]["by_rank"][0] += 1
                R.write_json(path, doc)
                R.write_json(Path(doc["store"]) / "close.json", doc)
        return rc

    monkeypatch.setattr(F, "RUN", execute)
    monkeypatch.setattr(F, "benchmark", lambda: R)
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    job = F.Job(out=tmp_path, scratch=tmp_path / "scratch", work=None, name="one", configuration="toy",
                phases=["record", "close", "replay"], workloads="1x1x4/2", blocks="0", resume_every=2,
                compile_once=True, require_decode_batch=fault == "decode-batch", checkpoint=toy["checkpoint"],
                minutes={"record": 5, "close": 6, "replay": 7})
    assert job({}) == int(fault is not None)
    assert commands == [("record", 300), ("replay", 780)]
    close, replay = job.rows["close"], job.rows["replay"]
    assert close["pass"] is (fault not in ("timeout", "lost-close", "bad-json"))
    assert replay["pass"] is (fault is None)
    assert replay["reason"] == {None: None, "timeout": "timeout", "lost-close": "no-evidence", "bad-json": "no-evidence",
                                "wrong-plan": "no-evidence", "decode-batch": "decode-batch-short"}[fault]
    if not fault:
        assert close["seconds"] == round(json.loads((tmp_path / "close/close.json").read_text())["compile_s"], 1)
        assert "reclose_s" not in replay["items"][0]["timings"] and replay["seconds"] >= 0


def test_decode_gate_rejects_a_successful_non_speculative_replay(toy, tmp_path, monkeypatch):
    monkeypatch.setattr(F, "RUN", in_process(toy))
    monkeypatch.setattr(F, "benchmark", lambda: R)
    monkeypatch.setattr(F.Job, "build", lambda self, kind: tmp_path / kind)
    job = F.Job(out=tmp_path, scratch=tmp_path / "scratch", work=None, name="batch", configuration="toy",
                phases=["record", "close", "replay"], workloads="1x1x4/2", blocks="0", resume_every=2,
                require_decode_batch=True, checkpoint=toy["checkpoint"])
    assert job({}) == 1
    result = job.rows["replay"]
    assert result["items"][0]["pass"] is True and result["reason"] == "decode-batch-short"
    report, = json.loads((tmp_path / "decode_batches.json").read_text())
    assert report["blocks_at_target"] == report["peak"] == 0
