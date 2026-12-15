"""`research.vqueue_slim`: the run beside each candidate of the verified queue of what graph2 doesn't check, launched and read
through `research.landing`, on its fakes (`test_landing`): `Harness`'s launches, run states, evidence and clock, `_slim`'s
ended run, and a lint log whose failure names its paths.  Pending while it launches or runs, infra when it registered no run,
never ran, was lost or was killed, fail on a step on the gate it failed, pass on every one it passed; each failure keyed by
the content the step reads at the candidate and at its base, so `vqueue.decide` takes one its base fails too as inherited;
`combine`'s table; and the check that gates: the after-landing run as shards, judged on the steps `main` waits for at the
base, each failure by the tests it names."""
from __future__ import annotations

import itertools
import json
import os
import shutil
import signal
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from research import merge
from research.merge import REPAIRED
from research.landing import (ACTIVE, AFTER_LANDING, AUTO_PLAN, LAUNCH_LOST_S, LOST_AFTER_S, NOT_STARTED, PLAN_WAIT_S,
                              SIGTERM_RC, SLIM_STEPS, Landing, shard_machines, step_paths, step_records)
from research.vqueue import (FAIL, INFRA, LIST_FAILED, PASS, PENDING, STATES, Advance, Candidate, Drop, Eject, Failed, Ready,
                             Red, Snapshot, Verdict, _inherited, _reading, decide, meets)
from research.vqueue_slim import (BUILD, CARRY_ENV, ENV, SUITE_RUNNER, CARRY_WAIT_S, CHECK, HEAVY_PART, LEAN_AUDIT_STEP, LEND_ENV, OWN_TRAIN,
                                  WHOLE, Read, _json, _text, _took, abandon, answers_suites, audit_built, audit_failures, audited,
                                  audits, based, borrowed, combine, failures, judge, key, lean_inputs, lean_reads, left,
                                  lends_suites, preferred, read_step, read_suite, reads, replaced, joined, shard_count,
                                  shards_registered, start, step_kind,
                                  step_test, suite_kind, suite_reads, traced_reads, unnamed)
from test_policy import LIVE, TEST
from test_landing import CI_TOML, GATED_TREE, LINT_LOG, MIRRORED, PREFLIGHTS, Harness, _main, _move_main, _plan_doc, _policy, _slim
from test_queue import World, _git
from test_vqueue_loop import NEW, PLAN, _check, env  # noqa: F401  (env: the loop's fixture)
from test_vqueue_loop import _row as _loop_row

#: policy.toml's `off_gate` in the tree: ratchet-gate is off the merge gate
OFF = ("circuit-check", "ratchet-gate")
#: what `step_paths` finds of `LINT_LOG`, a failed preflight-lints: its failing test and the path its failure names
LINT_PATHS = frozenset({"tests/test_repository.py", "tools/research/src/research/store/README.md"})
#: a graph build family declaring lean-agreement's reads in the shape the tree's does
BUILD_SRC = ('VERIFIER = "verity/protocols/proof/flock/prover/agreement"\nLEAN = "verity/protocols/proof/flock/verifier"\n'
             'CHECK_READS = (*(f"tools/check/{m}" for m in ("check.py", "settings.py")),\n'
             '               ".agents/skills/using-slack/registry.json")\n')
ART = "art:" + "ab" * 32
#: a `main` whose files each bounded step reads, beside one none of them does (docs/notes.md)
KEYED = {BUILD: BUILD_SRC, "tools/check/check.py": "# check\n", "tools/check/settings.py": "# settings\n",
         ".agents/skills/using-slack/registry.json": "{}\n", "uv.lock": "version = 1\n", "pyproject.toml": "[project]\n",
         "tools/x/pyproject.toml": "[project]\n", "verity/protocols/proof/flock/prover/agreement/ci.py": "# ci\n",
         "verity/protocols/proof/flock/verifier/Main.lean": "-- main\n", "artifacts.json": json.dumps({ART: "fixtures/golden/a.json"}),
         "fixtures/golden/a.json": "{}\n", "docs/notes.md": "notes\n"}
#: each step the run judges whose reads are bounded, with files of `KEYED` it reads and files it doesn't
BOUNDED = {"preflight-lock": (("uv.lock", "tools/x/pyproject.toml", "tools/check/check.py", ".python-version"),
                              ("verity/protocols/proof/flock/prover/agreement/ci.py", "fixtures/golden/a.json")),
           "lean-agreement": (("verity/protocols/proof/flock/prover/agreement/ci.py", "verity/protocols/proof/flock/verifier/Main.lean",
                               "tools/check/settings.py", ".agents/skills/using-slack/registry.json", "uv.lock"),
                              ("tools/x/pyproject.toml", "fixtures/golden/a.json", "tools/check/other.py")),
           "preflight-fixtures": (("artifacts.json", "fixtures/golden/a.json", "tools/research/src/research/x.py",
                                   "tools/check/check.py"), ("fixtures/golden/b.json", "tools/x/pyproject.toml"))}


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


class Beside(Harness):
    """`Harness`, whose launch of a run beside a check gives ``got`` when it is set: a detached launch's record, or the ids and
    tail of a train.sh that printed none."""
    got: dict | tuple[list[str], str] | None = None

    def launch_post(self, repo, commit, machine, steps, **kw):
        if self.got is None:
            return super().launch_post(repo, commit, machine, steps, **kw)
        self.posted.append((commit, steps, kw))
        return self.got


def _harness(world: World, monkeypatch, agreement: bool = False, off_gate: tuple[str, ...] = OFF, tree: dict | None = None,
             change: dict | None = None, **kw) -> tuple[Beside, str, str, list]:
    """`Beside` on `main` (with ``tree``'s files) under policy.toml's ``off_gate``, candidate ``sha`` one commit above it
    (``change``, else f.txt) in the queue's clone, and the bases and commits lean-agreement's check asked of
    (`merge.required_steps`), which finds it changed with ``agreement``."""
    _move_main(world, {**GATED_TREE, "tools/check/policy.toml": _policy(off_gate=off_gate), **(tree or {})})
    asked: list[tuple[str, str, str]] = []
    monkeypatch.setattr(merge, "required_steps", lambda repo, base, commit, tool, at=None: asked.append((base, commit, tool)) or (
        {"lean-agreement": ["verity/protocols/proof/flock/prover/"]} if agreement else {}))
    h = Beside(world, monkeypatch, **kw)
    h.q._clone()
    base, sha = _main(world), world.change(change or {"f.txt": "1\n"})
    _git(h.q.workdir, "fetch", "-q", "origin", f"refs/dev/{sha}")
    return h, base, sha, asked


def _failed(h: Beside, base: str, sha: str, step: str, inputs: frozenset[str] = frozenset(), kind: str = "own") -> Failed:
    """The `Failed` of ``step`` failed at candidate ``sha`` on ``base``: keyed by the content it reads at each, its one test
    the step's, the paths it names ``inputs``, and what it can have read the step's reads at ``sha`` (`reads`)."""
    got = reads(h.q.workdir, sha, step)
    return Failed(f"step {step}", key(h.q.workdir, sha, step), inputs, key(h.q.workdir, base, step), frozenset({step_test(step)}),
                  reads=got if isinstance(got, frozenset) else None, named=inputs, kind=kind)


def _rewrite(d, **steps: dict | None) -> None:
    """``d``'s steps.jsonl with each step ``steps`` names (``preflight_fixtures=...``) given those fields, or left out when None."""
    rows = []
    for st in step_records(d):
        key = st["step"].replace("-", "_")
        if key not in steps:
            rows.append(st)
        elif steps[key] is not None:
            rows.append({**st, **steps[key]})
    (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _down(rid: str, sha: str, why: str, launch: bool = False) -> Verdict:
    return Verdict(INFRA, (), (Failed(f"the run beside its check ({rid}) {why}", f"{sha}:{rid}", frozenset(), launch=launch),))


class Plans:
    """Drive's auto plans (`plan_shards`, `planned`) on ``d``: each one asked for gets a job's directory and a
    plan's (``tmp``'s job-K and plan-K, the plan's file in it), and is being made until ``answers`` holds what its plan's
    directory answers.  An answer is read once, as `drive._job_end` reads a job's end: its job's directory goes, and a job
    with none is gone with no exit."""

    def __init__(self, d, tmp: Path):
        self.asked: list[tuple[str, str, int | None, int | None]] = []
        self.answers: dict[str, tuple[dict | None, str | None]] = {}
        self.tmp = tmp
        d.plan_shards, d.planned = self.plan, self.planned

    def plan(self, repo, tip, steps, max_shards=None, n=None) -> dict:
        self.asked.append((tip, steps, max_shards, n))
        job, out = (self.tmp / f"{x}-{len(self.asked)}" for x in ("job", "plan"))
        job.mkdir(parents=True)
        out.mkdir()
        (out / AUTO_PLAN).write_text("{}\n")
        return {"dir": str(job), "pid": 7000 + len(self.asked), "out": str(out)}

    def planned(self, rec: dict) -> tuple[dict | None, str | None]:
        if not Path(rec["dir"]).is_dir():
            return None, "its process is gone with no exit written (a restart of the pod)"
        if (got := self.answers.get(rec["out"], (None, None))) != (None, None):
            shutil.rmtree(rec["dir"])
        return got


# -- start


@pytest.mark.parametrize("agreement", [False, True])
def test_start_launches_the_steps_beside_the_executors_check_with_main_below_as_its_base(world, monkeypatch, agreement):
    """The candidate's run: the steps it sends with `Landing.beside_args`' keywords, ``base`` the `main` below it, lean-agreement
    only when what it checks changed between them, and its record, with ``base``."""
    h, base, sha, asked = _harness(world, monkeypatch, agreement)
    rec = start(h.d, sha, base)
    steps = ["lean-agreement", "landing-gates", "ratchet-gate"] if agreement else ["landing-gates", "ratchet-gate"]
    assert h.posted == [(sha, ",".join(steps), {"base": base, "agreement": agreement, "no_regenerate": True,
                                                "train_from": OWN_TRAIN})]
    assert rec == {"ids": ["r-post-0"], "tip": sha, "base": base, "at": h.clock, "steps": steps,
                   **({} if agreement else {"skip": ["lean-agreement"]})}
    assert asked == [(base, sha, "check")]
    assert any(x == f"research queue vqueue: train.sh {sha[:12]} m1 --deferred {','.join(steps)} --base {base[:12]}"
               + (" --agreement" if agreement else "") + f" --no-regenerate beside candidate {sha[:12]}'s check: r-post-0"
               for x in world.logs), world.logs


def test_a_detached_launch_is_pending_until_it_prints_its_run_ids_which_judge_puts_in_the_record(world, monkeypatch, tmp_path):
    h, base, sha, _ = _harness(world, monkeypatch)
    h.got = launch = {"dir": str(tmp_path / "launch"), "pid": 1}
    printed: list[list[str] | None] = [None]
    h.d.launched = lambda got: (printed[0], "")
    rec = start(h.d, sha, base)
    assert rec == {"ids": [], "launch": launch, "tip": sha, "base": base, "at": h.clock, "steps": ["landing-gates", "ratchet-gate"],
                   "skip": ["lean-agreement"]}
    assert judge(h.d, rec) == Verdict(PENDING) and rec["launch"] == launch
    h.clock += LAUNCH_LOST_S
    printed[0] = ["r-1"]
    h.run_state["r-1"] = ("running", None, None)
    assert judge(h.d, rec) == Verdict(PENDING)
    assert rec == {"ids": ["r-1"], "tip": sha, "base": base, "at": h.clock, "steps": ["landing-gates", "ratchet-gate"], "skip": ["lean-agreement"]}


def test_shards_registered_gives_each_still_launching_shard_s_run_ids_once_it_printed_them_whatever_the_others_did(
        world, monkeypatch, tmp_path):
    """Of a record whose shards launch, each call gives the run ids each shard printed since the last, its launch dropped
    from it, one that registered no run giving none and one still launching kept as it is."""
    h, base, sha, _ = _harness(world, monkeypatch)
    dirs = [str(tmp_path / f"train-{k}") for k in (1, 2, 3)]
    printed: dict[str, tuple[list[str] | None, str]] = {dirs[0]: ([], "train.sh: refused"), dirs[1]: (["r-2"], ""),
                                                        dirs[2]: (None, "")}
    h.d.launched = lambda launch: printed[launch["dir"]]
    rec = {"ids": [], "tip": sha, "base": base, "at": h.clock, "shards": [{"ids": [], "launch": {"dir": d, "pid": 1}} for d in dirs]}
    assert shards_registered(h.d, rec) == ["r-2"]
    assert [("launch" in s, s["ids"]) for s in rec["shards"]] == [(False, []), (False, ["r-2"]), (True, [])]
    assert shards_registered(h.d, rec) == []
    printed[dirs[2]] = (["r-3"], "")
    assert shards_registered(h.d, rec) == ["r-3"] and not any("launch" in s for s in rec["shards"])
    assert shards_registered(h.d, rec) == []


def test_a_launch_that_registers_no_run_is_infra(world, monkeypatch, tmp_path):
    """A train.sh that printed no run ids: at once, `start` gives no record, which `judge` takes as infra; detached, `judge`
    finds it so, once it exited or `LAUNCH_LOST_S` after its launch, and keeps that in the record."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.got = ([], "train.sh: no machine answered")
    assert start(h.d, sha, base) is None
    assert any(x.endswith("registered no run: train.sh: no machine answered") for x in world.logs), world.logs
    assert judge(h.d, None) == Verdict(INFRA, (), (Failed("the run beside its check registered no run", ":no run", frozenset(),
                                                          launch=True),))
    h.got = launch = {"dir": str(tmp_path / "launch"), "pid": 1}
    h.d.launched = lambda got: ([], "train.sh: refused")
    rec = start(h.d, sha, base)
    want = Verdict(INFRA, (), (Failed(f"the run beside its check registered no run: train.sh: refused (log {launch['dir']}/log)",
                                      f"{sha}:no run", frozenset(), launch=True),))
    assert judge(h.d, rec) == want and "launch" not in rec and judge(h.d, rec) == want
    h.d.launched = lambda got: (None, "")
    rec = start(h.d, sha, base)
    h.clock += LAUNCH_LOST_S
    assert judge(h.d, rec) == Verdict(PENDING)
    h.clock += 1
    lost = judge(h.d, rec).infra[0]
    assert lost.task.startswith(f"the run beside its check registered no run: no run ids "
                            f"{LAUNCH_LOST_S // 60} min after its launch") and lost.launch
    assert judge(h.d, rec).infra == (lost,), "the record keeps it, launch and all"


@pytest.mark.parametrize("tail", [
    "train: no run launched in the wait; stopped its launcher (pid 7), so none launches later; see /l/log",
    "train: 0e4f on m1 (its process is gone with no exit written: a restart of the pod)",
    "train: 9644ff10525e on m1,m2 shard 1/5; log /l/train-9644ff10525e-1of5.log\nTerminated",
    'Traceback (most recent call last):\n  File "tools/check/check.py", line 9, in <module>\nImportError: boom\n'
    "train: no run launched; see /l/log",
    "train.sh: refused"])
def test_every_launch_that_registered_no_run_is_launch_only_infra(world, monkeypatch, tmp_path, tail):
    """A launch that registered no run started none of the candidate's steps, whatever ended its launcher (its wait, the pod,
    a signal, a check.py that refused or crashed): `Failed.launch`, which the loop retries and never splits a candidate for."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.got = {"dir": str(tmp_path / "launch"), "pid": 1}
    h.d.launched = lambda got: ([], tail)
    got = judge(h.d, start(h.d, sha, base))
    assert got.state == INFRA and got.infra[0].launch, got


@pytest.mark.parametrize("how", ["dry_run", "shadow"])
def test_a_dry_run_or_a_shadow_queue_launches_nothing(world, monkeypatch, how):
    h, base, sha, _ = _harness(world, monkeypatch, **({"shadow": True} if how == "shadow" else {}))
    h.d.dry_run = how == "dry_run"
    assert start(h.d, sha, base) is None and h.posted == []
    assert any(x.startswith(f"research queue vqueue: would launch train.sh {sha[:12]} m1 --deferred landing-gates,ratchet-gate --base")
               for x in world.logs), world.logs


def test_start_needs_the_queues_machines(world, monkeypatch):
    """The loop's Landing is built with no machines unless it is given drive.toml's `on`, and a train.sh with none registers
    nothing: `start` says so rather than launch it."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on = ""
    with pytest.raises(ValueError, match=r"build the Landing with drive.toml's `on` \(`research\.queue\.flags_at\(repo, main\)\.on`\)"):
        start(h.d, sha, base)
    assert h.posted == []


# -- judge


@pytest.mark.parametrize("state", ACTIVE)
def test_judge_is_pending_while_the_run_runs(world, monkeypatch, state):
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    h.run_state["r-post-0"] = (state, None, None)
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec


def test_judge_reads_the_runs_state_afresh_each_call(world, monkeypatch, tmp_path):
    """The loop's Landing outlives its ticks: `judge` reads each run's state every call."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    assert judge(h.d, rec) == Verdict(PENDING)
    _slim(h, tmp_path)
    assert judge(h.d, rec) == Verdict(PASS)


def test_a_run_that_passed_every_step_it_judges_passes(world, monkeypatch, tmp_path):
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path)
    assert [st["step"] for st in step_records(d)] == [*PREFLIGHTS, "landing-gates", "ratchet-gate"]
    assert judge(h.d, rec) == Verdict(PASS) and rec["verdict"] == {"state": PASS, "passed": ["landing-gates", *PREFLIGHTS]}


def test_a_failed_preflight_fails_the_candidate_with_the_paths_its_failure_names(world, monkeypatch, tmp_path):
    """No graph/v2 task runs the preflights: a failed one fails the candidate, its `Failed` holding the paths its failure names
    (`step_paths`), the paths the suspects are the members whose changes meet."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path, preflight_lints=LINT_LOG)
    (st,) = [st for st in step_records(d) if st["status"] == "failed"]
    assert step_paths(d, st) == LINT_PATHS
    assert judge(h.d, rec) == Verdict(FAIL, (_failed(h, base, sha, "preflight-lints", LINT_PATHS),), ended=True)


def test_a_failures_frames_are_named_from_the_repositorys_root_and_frames_outside_it_dropped(world, monkeypatch, tmp_path):
    """A traceback's frame is an absolute path, in the check's tree (job.json's `run.cwd`) or outside it: the `Failed` names
    one in the tree as its repository path, which meets that file and no other of its name, and drops one outside it (the
    interpreter's, the venv's), which no change of a member's touches."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path, preflight_lints='FAILED tests/test_x.py::test_y - KeyError\n'
                                           '  File "/scratch/r-1/tree/pkg/conftest.py", line 3\n'
                                           '  File "/scratch/r-1/tree/.venv/lib/python3.12/site-packages/x.py", line 9\n'
                                           '  File "/usr/lib/python3.12/runpy.py", line 1\n')
    (d / "job.json").write_text(json.dumps({"run": {"cwd": "/scratch/r-1/tree/"}}))
    (st,) = [st for st in step_records(d) if st["status"] == "failed"]
    (failed,) = judge(h.d, rec).failed
    assert failed.inputs == failed.named == step_paths(d, st) == {"tests/test_x.py", "pkg/conftest.py"}
    assert not meets({"conftest.py"}, failed.inputs) and not meets({"other/pkg/conftest.py"}, failed.inputs)


@pytest.mark.parametrize("off_gate", [OFF, ("circuit-check",)])
def test_a_red_ratchet_gate_fails_the_candidate_only_on_the_gate(world, monkeypatch, tmp_path, off_gate):
    """ratchet-gate is off the gate in the tree, so its red holds no candidate; on the gate, the candidate's own policy.toml
    says so, it fails it."""
    h, base, sha, _ = _harness(world, monkeypatch, off_gate=off_gate)
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, ratchet_gate="  merge 1 (0123456789ab): failed: grows p01.json 2 -> 3 entries\n")
    assert judge(h.d, rec) == (Verdict(PASS) if "ratchet-gate" in off_gate else
                               Verdict(FAIL, (_failed(h, base, sha, "ratchet-gate"),), ended=True))


@pytest.mark.parametrize("agreement", [True, False])
def test_lean_agreement_is_judged_only_when_the_run_ran_it(world, monkeypatch, tmp_path, agreement):
    """Run, a red lean-agreement fails the candidate, with no path when its log names none; skipped, it isn't judged."""
    h, base, sha, _ = _harness(world, monkeypatch, agreement)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path, **({"lean_agreement": "lean-agreement: the verifiers disagree on 3 of 40 vectors\n"} if agreement else {}))
    assert ("lean-agreement" in {st["step"] for st in step_records(d)}) is agreement
    assert judge(h.d, rec) == (Verdict(FAIL, (_failed(h, base, sha, "lean-agreement"),), ended=True) if agreement else Verdict(PASS))


@pytest.mark.parametrize("rc, why", [(NOT_STARTED, f"never ran or was stopped (done rc={NOT_STARTED})"),
                                     (SIGTERM_RC, f"never ran or was stopped (done rc={SIGTERM_RC})"),
                                     (137, "was killed (done rc=137)"), (-9, "was killed (done rc=-9)")])
def test_a_run_that_never_ran_was_stopped_or_was_killed_is_infra(world, monkeypatch, rc, why):
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    h.run_state["r-post-0"] = ("done", rc, None)
    assert judge(h.d, rec) == _down("r-post-0", sha, why, launch=rc in (NOT_STARTED, SIGTERM_RC))


def test_a_step_its_machine_killed_is_infra_and_no_failure(world, monkeypatch, tmp_path):
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path, preflight_fixtures="Killed\n")
    _rewrite(d, preflight_fixtures={"rc": 137})
    assert judge(h.d, rec) == _down("r-post-0", sha, "was killed (done rc=1)")


def test_a_run_killed_after_passing_every_step_it_judges_passes(world, monkeypatch, tmp_path):
    """Killed in ratchet-gate, off the gate, once every preflight passed: what it judges passed."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path)
    _rewrite(d, ratchet_gate={"status": "failed", "rc": 137})
    h.run_state["r-post-0"] = ("done", 137, None)
    assert judge(h.d, rec) == Verdict(PASS)


def test_a_run_with_no_state_for_lost_after_s_is_infra(world, monkeypatch):
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    h.run_state["r-post-0"] = ("unknown", None, None)
    h.clock += LOST_AFTER_S
    assert judge(h.d, rec) == Verdict(PENDING)
    h.clock += 1
    assert judge(h.d, rec) == _down("r-post-0", sha, "was lost")


@pytest.mark.parametrize("fixtures", [None, {"status": "stopped"}])
def test_a_run_that_ended_failing_nothing_without_passing_a_step_it_judges_is_infra(world, monkeypatch, tmp_path, fixtures):
    """Its exit 0 says only that nothing failed: a step absent from its steps.jsonl, or one a cancel stopped (`not_run`), gave
    no verdict."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    _rewrite(_slim(h, tmp_path), preflight_fixtures=fixtures)
    assert judge(h.d, rec) == _down("r-post-0", sha, "ended (done rc=0) without passing preflight-fixtures: each skipped, or "
                                                     "absent from its steps.jsonl")


@pytest.mark.parametrize("steps, launch", [(None, True), ('{"step": "preflight-lock", "status": "passed"}\n', False)])
def test_a_run_that_failed_before_any_step_is_launch_only_infra_and_one_that_started_its_steps_is_not(
        world, monkeypatch, tmp_path, steps, launch):
    """A check.py that refused its own plan or settings exits 2 having started none of the candidate's steps (no steps.jsonl):
    launch-only infra (`Failed.launch`), which the loop never splits a candidate for.  One that failed after it started a
    step is any other infra.  Either way its record keeps the machines its failed runs ran on (``erred_on``)."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = tmp_path / "r-post-0"
    d.mkdir()
    if steps is not None:
        (d / "steps.jsonl").write_text(steps)
    h.run_state["r-post-0"], h.evidence = ("done", 2, None, None, "m1"), [d]
    got = judge(h.d, rec)
    assert got.state == INFRA and got.infra[0].launch is launch, got
    assert got.infra[0].task.startswith("the run beside its check (r-post-0) ended (done rc=2) without passing ")
    assert rec["erred_on"] == ["m1"]


@pytest.mark.parametrize("shards, on, want", [(0, "m1,m2", ["m2"]), (0, "m1", ["m1"]),
                                              (3, "m1,m2,m3,m4", ["m4,m2,m3", "m2,m3,m4", "m3,m4,m2"]),
                                              (2, "m1,m2,m3", ["m3,m2", "m2,m3"])])
def test_a_launch_again_after_infra_goes_to_other_machines_of_each_shards_set(world, monkeypatch, shards, on, want):
    """`start` with ``avoid`` (the machines the runs before failed on, ``erred_on``) launches each shard on its set but those
    (its own machines, then the others it falls back on, `shard_machines`), the whole set where that leaves none, and the
    record keeps them."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, machines, launch = on, [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    rec = start(h.d, sha, base, **({"shards": shards} if shards else {}), avoid=["m1"])
    assert machines == want and rec["avoid"] == ["m1"]


def test_a_rebuilds_shards_name_their_predecessors_machines_first_and_every_other_after(world, monkeypatch):
    """`start` with ``prefer`` (each shard's machines its dropped predecessor's took, `preferred`) launches each shard on its
    set with its own of them first and the rest of the set after in its order, those the set lacks or ``avoid`` names left
    out, and the record keeps them.  check.py places a check on the first machine of its list with a slot free
    (`check.choose`, `test_placement`): on the predecessor's while it has one, where its passes are kept, and at once on the
    next with one free while it has none, never waiting there."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, machines, launch = "m1,m2,m3,m4", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    rec = start(h.d, sha, base, shards=3, prefer=[["m4"], [], ["m2", "m9"]])
    assert machines == ["m4,m1,m2,m3", "m2,m3,m4,m1", "m2,m3,m4,m1"] and rec["prefer"] == [["m4"], [], ["m2", "m9"]]
    assert any(x.endswith(f"as candidate {sha[:12]}'s check, each shard first on what its predecessor's took (m4; -; m2,m9): "
                          "r-post-0 r-post-1 r-post-2") for x in world.logs), world.logs
    start(h.d, sha, base, shards=3, prefer=[["m4"]], avoid=["m4"])
    assert machines[3:] == ["m1,m2,m3", "m2,m3,m1", "m3,m1,m2"]
    assert start(h.d, sha, base, shards=1, prefer=[["m3"]])["prefer"] == [["m3"]] and machines[6] == "m3,m1,m2,m4"
    assert "prefer" not in start(h.d, sha, base, shards=3, prefer=[[], []]) and machines[7:] == shard_machines("m1,m2,m3,m4", 3)


def test_an_auto_plans_shards_launched_later_prefer_the_machines_the_record_keeps(world, monkeypatch, tmp_path):
    """An auto plan's shards launch once the plan is made (`_planned`), each on its set with the record's ``prefer`` first."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, machines, launch = "m1,m2,m3", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    plans = Plans(h.d, tmp_path)
    rec = start(h.d, sha, base, shards="auto:3", prefer=[["m3"], ["m1"]])
    assert machines == [] and rec["prefer"] == [["m3"], ["m1"]]
    plans.answers[rec["plan"]["out"]] = (_plan_doc(3), None)
    assert judge(h.d, json.loads(json.dumps(rec))) == Verdict(PENDING)
    assert machines == ["m3,m1,m2", "m1,m2,m3", "m3,m1,m2"]


def test_judge_keeps_its_verdict_in_the_record_and_reads_the_run_no_more(world, monkeypatch, tmp_path):
    """The record, saved as JSON, gives the same verdict without reading the run's state or records again: preflight-lints
    reads the whole tree, so its failure keeps no reads, and None comes back."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, preflight_lints=LINT_LOG)
    got = judge(h.d, rec)
    f = _failed(h, base, sha, "preflight-lints", LINT_PATHS)
    assert rec["verdict"] == {"state": FAIL, "failed": [{"task": "step preflight-lints", "key": f.key, "inputs": sorted(LINT_PATHS),
                                                         "base_key": f.base_key, "tests": ["step:preflight-lints"],
                                                         "named": sorted(LINT_PATHS), "kind": "own"}],
                              "passed": [s for s in PREFLIGHTS if s != "preflight-lints"]}
    assert got.failed[0].reads is None
    saved = json.loads(json.dumps(rec))
    h.d.states = h.d.evidence = None
    assert judge(h.d, saved) == got == judge(h.d, rec)


def test_start_and_judge_write_nothing_to_the_queues_state_and_tell_and_stop_nothing(world, monkeypatch, tmp_path):
    h, base, sha, _ = _harness(world, monkeypatch)
    before = h.q.load_state()
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, preflight_lints=LINT_LOG)
    assert judge(h.d, rec).state == FAIL
    assert h.q.load_state() == before and h.posts == [] and h.cancelled == []


# -- the check that gates

#: lean-audit's log of a package that failed its build, in the scratch tree ``n``, and one more failure it may print
AUDIT = ("AUDIT /w/lean-audit-scratch-{n}-x/security/Proofs: FAIL; built WITHOUT a sandbox\n  build: exit 1\n"
         "    error: ../Proofs/A.lean:100:2: Tactic `rfl` failed\n  closure: {n} modules checked, 2 reused\n"
         "  trust gap: 2 premises outside their trust\n    G: 2 (a, b)\n")
RECORD = "  record: the statement of G changed\n"


@pytest.mark.parametrize("shards", [1, 3])
def test_start_launches_each_shard_with_the_loops_own_train_sh(world, monkeypatch, shards):
    """A candidate's tree doesn't decide how long its launch is waited for: every launch runs the loop's own train.sh, this
    tree's, which the loop's pin deploys."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, given, launch = "m1,m2,m3", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, train_from=None, **kw: given.append(train_from) or launch(
        repo, commit, machine, steps, **kw)
    start(h.d, sha, base, shards=shards)
    assert given == [OWN_TRAIN] * shards and OWN_TRAIN.is_file()
    assert OWN_TRAIN == Path(__file__).resolve().parents[3] / "tools" / "check" / "train.sh"


@pytest.mark.parametrize("agreement", [False, True])
def test_start_with_shards_launches_the_after_landing_run_of_every_step_a_shard_a_launch(world, monkeypatch, agreement):
    """The check that gates is the after-landing run of the candidate above ``base``: every step sent, with
    `Landing.beside_args`' keywords, `--shard K/N` on shard K's machines, the record holding each shard's run ids and its
    ``gate``."""
    h, base, sha, _ = _harness(world, monkeypatch, agreement)
    h.d.on, machines, launch = "m1,m2,m3,m4", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    rec = start(h.d, sha, base, shards=3)
    kw = h.d.beside_args(sha, base)[0]
    assert kw == {"base": base, "agreement": agreement, "no_regenerate": True}
    assert h.posted == [(sha, ",".join(AFTER_LANDING), {**kw, "shard": f"{k}/3", "train_from": OWN_TRAIN}) for k in (1, 2, 3)]
    assert machines == shard_machines("m1,m2,m3,m4", 3) == ["m1,m4,m2,m3", "m2,m3,m4,m1", "m3,m4,m1,m2"]
    assert rec == {"ids": ["r-post-0", "r-post-1", "r-post-2"], "groups": [["r-post-0"], ["r-post-1"], ["r-post-2"]],
                   "tip": sha, "base": base, "at": h.clock, "gate": CHECK,
                   "steps": [s for s in AFTER_LANDING if agreement or s != "lean-agreement"],
                   **({} if agreement else {"skip": ["lean-agreement"]})}
    whole = start(h.d, sha, base, shards=1)
    assert h.posted[3] == (sha, ",".join(AFTER_LANDING), {**kw, "train_from": OWN_TRAIN}) and machines[3] == "m1,m2,m3,m4"
    assert whole == {**{k: v for k, v in rec.items() if k != "groups"}, "ids": ["r-post-3"]}


def test_each_shard_takes_its_own_machines_first_then_every_other_from_the_next_shards_on():
    """A shard never waits in one machine's line while a slot elsewhere stands free: given one machine of its own (the fifth of
    five shards over nine machines), its runs queued there behind each other while slots on the other eight stood free.  Its
    own machines come first, so with slots free the shards keep apart and their caches warm; then every other machine, each
    shard's from the next shard's own on, so two shards whose own are busy fall back on different machines first."""
    nine = ",".join(f"m{k}" for k in range(1, 10))
    assert shard_machines(nine, 3) == ["m1,m4,m7,m2,m3,m5,m6,m8,m9", "m2,m5,m8,m3,m4,m6,m7,m9,m1",
                                       "m3,m6,m9,m4,m5,m7,m8,m1,m2"]
    assert shard_machines(nine, 5) == ["m1,m6,m2,m3,m4,m5,m7,m8,m9", "m2,m7,m3,m4,m5,m6,m8,m9,m1", "m3,m8,m4,m5,m6,m7,m9,m1,m2",
                                       "m4,m9,m5,m6,m7,m8,m1,m2,m3", "m5,m6,m7,m8,m9,m1,m2,m3,m4"]
    assert shard_machines("m1,m2", 3) == ["m1,m2", "m2,m1", "m1,m2"]          # fewer machines than shards: one own, shared
    assert shard_machines("m1", 2) == ["m1", "m1"] and shard_machines(nine, 1) == [nine]
    machines = nine.split(",")
    for n in (2, 3, 5, 9):
        lists = [s.split(",") for s in shard_machines(nine, n)]
        own = [ms[:len(machines[k::n])] for k, ms in enumerate(lists)]
        assert all(sorted(ms) == sorted(machines) for ms in lists)                    # every machine, once each
        assert sorted(sum(own, [])) == sorted(machines)                                # the own lists split them
        assert len({ms[len(o)] for ms, o in zip(lists, own)}) == n                      # the first fallbacks all differ
    assert all(sorted(s.split(",")) == sorted(machines) for s in shard_machines(nine, 11))


@pytest.mark.parametrize("shards", [0, 1, 3, "auto:2"])
@pytest.mark.parametrize("drops", [False, True])
def test_a_candidate_is_sent_only_the_steps_its_own_ci_toml_declares_as_jobs(world, monkeypatch, tmp_path, shards, drops):
    """check.py refuses a `--deferred` naming a job the candidate's own ci.toml doesn't declare (`declared_steps`): a candidate
    whose ci.toml drops a step's job (lean-suites, or ratchet-gate beside its check) is sent every other step, beside its
    check, whole, as each shard or to its auto plan, with one line naming the step; one declaring every step is sent them all."""
    dropped = "lean-suites" if shards else "ratchet-gate"
    jobs = CI_TOML.replace(f'[[job]]\nname = "{dropped}"\nowner = "ci"\ngroup = 1\n', "")
    assert jobs != CI_TOML
    h, base, sha, _ = _harness(world, monkeypatch, agreement=True,
                               change={"tools/check/ci.toml": jobs} if drops else None)
    h.d.on, plans = "m1,m2,m3", Plans(h.d, tmp_path)
    start(h.d, sha, base, shards=shards)
    want = ",".join(s for s in (AFTER_LANDING if shards else SLIM_STEPS) if not (drops and s == dropped))
    sent = [steps for _, steps, _ in h.posted] + [steps for _, steps, *_ in plans.asked]
    assert sent == [want] * {0: 1, 1: 1, 3: 3, "auto:2": 1}[shards]
    said = (f"research queue vqueue: candidate {sha[:12]}'s tools/check/ci.toml declares no job {dropped}, which "
            "check.py refuses: left out of its --deferred")
    assert (said in world.logs) == drops and not any("ci.toml can't be read" in x for x in world.logs)


@pytest.mark.parametrize("ci", [None, "not toml ["])
def test_a_candidate_whose_ci_toml_can_t_be_read_is_sent_every_step_and_one_line_says_so(world, monkeypatch, ci):
    """Where git can't read the candidate's ci.toml (gone, or not TOML), `declared_steps` can't say which jobs it declares: its
    check is sent every step, as before the tree's own list was read, and one line says why."""
    h, base, sha, _ = _harness(world, monkeypatch, change={"tools/check/ci.toml": ci})
    start(h.d, sha, base, shards=1)
    assert [steps for _, steps, _ in h.posted] == [",".join(AFTER_LANDING)]
    assert world.logs.count(f"research queue vqueue: candidate {sha[:12]}'s tools/check/ci.toml can't be read: its "
                            f"--deferred keeps every step ({','.join(AFTER_LANDING)})") == 1


def test_every_shard_of_a_candidates_check_leaves_out_the_tests_the_loops_list_names(world, monkeypatch, tmp_path):
    """The loop's deselect list, read at each launch: every shard is sent the node ids it names (`train.sh --deselect`), written
    beside it; a line that is no node id is logged and left out, so a typo drops no test and reds no candidate; no list, or one
    naming none, sends none."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, listed = "m1,m2,m3", tmp_path / "deselect"
    ids = ["tests/tools/verity/circuit_check/test_circuit_check.py::test_every_call_the_suite_checks_is_partitioned",
           "tests/verity/protocols/run/verifier/lean/test_composition_difftest.py::test_remote_refusals_agree"]
    listed.write_text(f"# over 5 minutes\n\n{ids[0]}\nnot a node id\n/abs/test_x.py::t\n{ids[1]}\n{ids[0]}\n")
    start(h.d, sha, base, shards=3, deselect=listed)
    sent = tmp_path / "deselect.sent"
    assert [kw.get("deselect") for _commit, _steps, kw in h.posted] == [str(sent)] * 3
    assert sent.read_text().splitlines() == ids
    assert any("2 line(s) not a test's node id" in x and "not a node id; /abs/test_x.py::t" in x for x in world.logs), world.logs
    assert any(f"--deselect {sent} (2 tests) as 3 shards" in x for x in world.logs), world.logs
    for text in (None, "# none yet\n"):
        listed.unlink(missing_ok=True)
        if text is not None:
            listed.write_text(text)
        h.posted.clear()
        start(h.d, sha, base, shards=3, deselect=listed)
        assert len(h.posted) == 3 and not any("deselect" in kw for _commit, _steps, kw in h.posted)


@pytest.mark.parametrize("second", [["r-2"], []])
def test_a_sharded_launch_is_read_once_every_shard_printed_and_a_shard_that_registered_no_run_stops_the_others(
        world, monkeypatch, tmp_path, second):
    """Each shard's train.sh runs detached: pending until every one printed its run ids, none read before (a launch read
    once is gone, and the record is saved between), then the run's ids are every shard's.  One that printed none is infra,
    the shards that registered a run cancelled."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, printed = "m1,m2", {}
    launches = [{"dir": str(tmp_path / f"launch-{k}"), "pid": 1} for k in (1, 2)]
    h.d.launch_after_landing = lambda *a, **kw: launches[int(kw["shard"][0]) - 1]
    h.d.launched = lambda got: (printed.get(got["dir"]), "train.sh: no slot")
    rec = start(h.d, sha, base, shards=2)
    assert rec["ids"] == [] and rec["shards"] == [{"ids": [], "launch": x} for x in launches]
    assert judge(h.d, rec) == Verdict(PENDING)
    printed[launches[0]["dir"]] = ["r-1"]
    assert judge(h.d, rec) == Verdict(PENDING) and [r["launch"] for r in rec["shards"]] == launches
    printed[launches[1]["dir"]], h.run_state["r-1"], h.run_state["r-2"] = second, ("running", None, None), ("running", None, None)
    got = judge(h.d, json.loads(json.dumps(rec)) if second else rec)
    if second:
        assert got == Verdict(PENDING) and h.cancelled == []
        assert judge(h.d, rec) == Verdict(PENDING) and (rec["ids"], rec["groups"]) == (["r-1", "r-2"], [["r-1"], ["r-2"]])
        assert "shards" not in rec and "verdict" not in rec
    else:
        assert got.state == INFRA and "registered no run: shard 2/2: train.sh: no slot" in got.infra[0].task
        assert got.infra[0].launch and h.cancelled == ["r-1"] and judge(h.d, rec) == got


def test_a_shard_that_registered_no_run_waits_for_the_others_launches_and_cancels_every_run_they_registered(
        world, monkeypatch, tmp_path):
    """A shard whose train.sh registered no run settles the check only once every other shard's launch has ended, and the
    runs those registered, before it or after it in the record, are all cancelled: none runs on for a check that is infra,
    whatever the loop does with it next (a drop, or an enqueue again that starts a new record)."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, printed = "m1,m2,m3", {}
    launches = [{"dir": str(tmp_path / f"launch-{k}"), "pid": 1} for k in (1, 2, 3)]
    h.d.launch_after_landing = lambda *a, **kw: launches[int(kw["shard"][0]) - 1]
    h.d.launched = lambda got: (printed.get(got["dir"]), "train: check.py exited 75 before launching a run")
    rec = start(h.d, sha, base, shards=3)
    printed[launches[0]["dir"]], printed[launches[2]["dir"]] = [], ["r-3"]
    assert judge(h.d, rec) == Verdict(PENDING) and h.cancelled == []
    assert [r["launch"] for r in rec["shards"]] == launches
    printed[launches[1]["dir"]] = ["r-2"]
    got = judge(h.d, rec)
    assert got.state == INFRA and "registered no run: shard 1/3: train: check.py exited 75" in got.infra[0].task
    assert got.infra[0].launch and h.cancelled == ["r-2", "r-3"] and judge(h.d, rec) == got


def test_a_shard_whose_train_sh_printed_no_run_at_once_stops_the_others_and_start_gives_no_record(world, monkeypatch):
    """A shard launched at once whose train.sh printed no run ids: the shards that registered a run are cancelled, and `start`
    logs that shard's tail and gives no record, which `judge` takes as infra."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, launch = "m1,m2,m3", h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: (
        ([], "train.sh: no slot") if kw["shard"] == "2/3" else launch(repo, commit, machine, steps, **kw))
    assert start(h.d, sha, base, shards=3) is None and h.cancelled == ["r-post-0", "r-post-1"]
    assert world.logs[-1].endswith(f"as 3 shards as candidate {sha[:12]}'s check registered no run: train.sh: no slot")


def test_shards_are_n_of_ci_tomls_plan_or_auto_n_of_an_auto_plan():
    assert [shard_count(s) for s in (0, 3, "auto:6", "auto:12")] == [(0, False), (3, False), (6, True), (12, True)]
    for bad in ("auto:0", "auto:", "auto:6x", "auto:-1", " auto:6", "6", "x:6"):
        with pytest.raises(ValueError, match="or auto:N"):
            shard_count(bad)


@pytest.mark.parametrize("detached", [False, True])
def test_start_with_auto_shards_has_the_candidates_plan_made_and_the_judge_that_finds_it_launches_its_n_shards(
        world, monkeypatch, tmp_path, detached):
    """`auto:N`: `start` launches no shard but has the auto plan of the candidate's tree made, of every after-landing step and
    exactly N shards (`check.py --shard-plan --deferred STEPS --n N`); pending while it is made, and the first `judge` that
    finds it made launches each shard `--shard auto:K/N` with its file on shard K's machines, the plan read once.  The file
    goes once every shard has its run ids, each having sent it with its run."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, machines, printed, launches, post = "m1,m2,m3,m4,m5,m6", [], {}, [], h.d.launch_after_landing
    plans = Plans(h.d, tmp_path)

    def launch(repo, commit, machine, steps, **kw):
        machines.append(machine)
        if not detached:
            return post(repo, commit, machine, steps, **kw)
        h.posted.append((commit, steps, kw))
        launches.append(got := {"dir": str(tmp_path / f"launch-{len(launches) + 1}"), "pid": 1})
        return got

    h.d.launch_after_landing, h.d.launched = launch, lambda got: (printed.get(got["dir"]), "")
    rec = start(h.d, sha, base, shards="auto:6")
    kw, out = h.d.beside_args(sha, base)[0], tmp_path / "plan-1"
    assert plans.asked == [(sha, ",".join(AFTER_LANDING), None, 6)] and h.posted == []
    assert rec == {"ids": [], "plan": {"dir": str(tmp_path / "job-1"), "pid": 7001, "out": str(out), "n": 6,
                                       "deferred": ",".join(AFTER_LANDING), "kw": kw},
                   "tip": sha, "base": base, "at": h.clock, "gate": CHECK, "skip": ["lean-agreement"],
                   "steps": [s for s in AFTER_LANDING if s != "lean-agreement"]}
    assert any(x.endswith(f"as an auto plan's 6 shards as candidate {sha[:12]}'s check: planning") for x in world.logs)
    h.clock += PLAN_WAIT_S
    assert judge(h.d, rec) == Verdict(PENDING) and h.posted == [] and "made" not in rec["plan"]
    rec = json.loads(json.dumps(rec))
    plans.answers[str(out)] = (_plan_doc(6), None)
    h.clock += 60
    assert judge(h.d, rec) == Verdict(PENDING)
    assert h.posted == [(sha, ",".join(AFTER_LANDING), {**kw, "shard": f"auto:{k}/6", "shard_plan": str(out / AUTO_PLAN),
                                                        "train_from": OWN_TRAIN}) for k in range(1, 7)]
    assert machines == shard_machines(h.d.on, 6) == [",".join(f"m{(k + i) % 6 + 1}" for i in range(6)) for k in range(6)]
    assert rec["plan"]["made"] == {"digest": "d" * 64, "predicted_s": 3600.0} and rec["at"] == h.clock
    ids = [f"r-{k}" for k in range(1, 7)] if detached else [f"r-post-{k}" for k in range(6)]
    said = "launching" if detached else " ".join(ids)
    assert any(x.endswith(f": auto plan {'d' * 12}, predicted wall 60 min: {said}") for x in world.logs), world.logs
    if detached:
        assert rec["ids"] == [] and [r["launch"] for r in rec["shards"]] == launches and (out / AUTO_PLAN).is_file()
        rec = json.loads(json.dumps(rec))
        printed.update({x["dir"]: [f"r-{k}"] for k, x in enumerate(launches, 1)})
        h.run_state.update({f"r-{k}": ("running", None, None) for k in range(1, 7)})
        assert judge(h.d, rec) == Verdict(PENDING)
    assert (rec["ids"], rec["groups"], "shards" in rec) == (ids, [[i] for i in ids], False)
    assert not out.exists() and not (tmp_path / "job-1").exists()
    assert judge(h.d, json.loads(json.dumps(rec))) == Verdict(PENDING) and len(h.posted) == 6, "its shards launch once"


def test_a_shard_of_an_auto_plan_that_registered_no_run_stops_the_others_and_the_plans_file_goes(world, monkeypatch, tmp_path):
    """As a shard of ci.toml's plan does, one of an auto plan's that printed no run ids stops the others, and no shard sends the
    plan's file any more."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, printed = "m1,m2", {}
    plans = Plans(h.d, tmp_path)
    launches = [{"dir": str(tmp_path / f"launch-{k}"), "pid": 1} for k in (1, 2)]
    h.d.launch_after_landing = lambda *a, **kw: launches[int(kw["shard"].removeprefix("auto:").split("/")[0]) - 1]
    h.d.launched = lambda got: (printed.get(got["dir"]), "train.sh: no slot")
    rec = start(h.d, sha, base, shards="auto:2")
    plans.answers[rec["plan"]["out"]] = (_plan_doc(2), None)
    assert judge(h.d, rec) == Verdict(PENDING) and (Path(rec["plan"]["out"]) / AUTO_PLAN).is_file()
    printed.update({launches[0]["dir"]: ["r-1"], launches[1]["dir"]: []})
    h.run_state["r-1"] = ("running", None, None)
    got = judge(h.d, rec)
    assert got.state == INFRA and "registered no run: shard 2/2: train.sh: no slot" in got.infra[0].task
    assert h.cancelled == ["r-1"] and not Path(rec["plan"]["out"]).exists()


def _plans(*plans: list[list[str]]) -> str:
    """`CI_TOML` with a `[[plan]]` of each of ``plans``' shards."""
    return CI_TOML + "".join(f"[[plan]]\nshards = {json.dumps(p)}\n" for p in plans)


#: a three-shard plan whose second shard audits security/Proofs, and a two-shard one naming it in none
HEAVY_PLAN = [["pytest"], [HEAVY_PART, "lean-audit:security/Properties"], ["lean-audit:*", "circuit-check"]]
REST_PLAN = [["lean-audit:*", "lean-build"], ["pytest"]]


@pytest.mark.parametrize("shards, plan, heavy", [
    (3, HEAVY_PLAN, ["m1,m2,m3", "big", "m3,m1,m2"]), (2, REST_PLAN, ["big", "m2,m3,m1"]), (3, None, ["big"] * 3),
    (1, HEAVY_PLAN, ["big"]),
], ids=["names-it", "rest", "unread", "whole"])
def test_with_heavy_on_the_shard_that_audits_security_proofs_alone_launches_on_the_heavy_machines(
        world, monkeypatch, shards, plan, heavy):
    """`heavy_on`: the shard that audits `HEAVY_PART`, found in the candidate's own ci.toml plan with N shards (here the second,
    not the first), launches on those machines alone and the others on theirs; a plan naming it in no shard sends the one
    auditing `lean-audit:*`; no plan of N shards sends every shard, logged; a whole run goes there.  Without it, each
    shard launches on its usual machines and the record is as before."""
    h, base, sha, _ = _harness(world, monkeypatch, change={"tools/check/ci.toml": _plans(
        *([plan] if plan else []), [["pytest"]] * (5 - shards))})
    h.d.on, machines, launch = "m1,m2,m3", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    plain = start(h.d, sha, base, shards=shards)
    usual = shard_machines("m1,m2,m3", shards) if shards > 1 else ["m1,m2,m3"]
    assert machines == usual and "heavy_on" not in plain
    machines.clear()
    rec = start(h.d, sha, base, shards=shards, heavy_on="big")
    assert machines == heavy and rec["heavy_on"] == "big"
    assert {k: v for k, v in rec.items() if k not in ("ids", "groups", "heavy_on")} == {
        k: v for k, v in plain.items() if k not in ("ids", "groups")}
    unread = f"candidate {sha[:12]}'s plan of {shards} shards can't be read or names neither {HEAVY_PART} nor lean-audit:*"
    assert any(unread in x for x in world.logs) == (plan is None and shards > 1)


def test_heavy_on_moves_no_run_that_audits_nothing(world, monkeypatch):
    """The run beside a check under graph2 (no shards) runs no lean-audit, nor does a check taking lean-audit's verdict from a
    candidate below (``audit_from``): ``heavy_on`` moves neither."""
    h, base, sha, _ = _harness(world, monkeypatch, change={"tools/check/ci.toml": _plans(HEAVY_PLAN)})
    h.d.on, machines, launch = "m1,m2,m3", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    assert "heavy_on" not in start(h.d, sha, base, heavy_on="big")
    assert "heavy_on" not in start(h.d, sha, base, shards=3, audit_from=base, heavy_on="big")
    assert machines == ["m1,m2,m3", "m1,m2,m3", "m2,m3,m1", "m3,m1,m2"]


def test_with_heavy_on_the_auto_plan_shard_that_audits_security_proofs_launches_on_the_heavy_machines(
        world, monkeypatch, tmp_path):
    """An auto plan's shards launch once it is made: the one its plan gives `HEAVY_PART` goes on the heavy machines, which the
    record kept from `start`."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, machines, launch = "m1,m2,m3", [], h.d.launch_after_landing
    h.d.launch_after_landing = lambda repo, commit, machine, steps, **kw: machines.append(machine) or launch(repo, commit, machine,
                                                                                                         steps, **kw)
    plans = Plans(h.d, tmp_path)
    rec = json.loads(json.dumps(start(h.d, sha, base, shards="auto:3", heavy_on="big")))
    assert rec["heavy_on"] == "big" and machines == []
    shards = [{"parts": HEAVY_PLAN[k]} for k in (0, 2, 1)]
    plans.answers[rec["plan"]["out"]] = ({**_plan_doc(3), "shards": shards}, None)
    assert judge(h.d, rec) == Verdict(PENDING) and machines == ["m1,m2,m3", "m2,m3,m1", "big"]


@pytest.mark.parametrize("how", ["failed", "lost", "late", "another n"])
def test_an_auto_plan_that_failed_or_was_not_made_in_time_is_infra_its_directories_gone(world, monkeypatch, tmp_path, how):
    """A plan that failed (`check.py --shard-plan` exited nonzero, or the pod lost its job), has another N than asked, or wasn't
    made `PLAN_WAIT_S` after the start (its job stopped): infra, kept, no shard launched, the plan's directories removed, and
    launch-only (`Failed.launch`): none of the candidate's steps ran."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, stopped = "m1,m2", []
    plans = Plans(h.d, tmp_path)
    monkeypatch.setattr("research.vqueue_slim.os.killpg", lambda pid, sig: stopped.append((pid, sig)))
    rec = start(h.d, sha, base, shards="auto:2")
    gone = "its process is gone with no exit written (a restart of the pod)"
    plans.answers[rec["plan"]["out"]] = {"failed": (None, "`check.py --shard-plan` exited 2: no costs"), "lost": (None, gone),
                                         "late": (None, None), "another n": (_plan_doc(3), None)}[how]
    h.clock += PLAN_WAIT_S
    if how == "late":
        assert judge(h.d, rec) == Verdict(PENDING) and stopped == []
        h.clock += 1
    got = judge(h.d, rec)
    why = {"failed": "failed: `check.py --shard-plan` exited 2: no costs", "lost": f"failed: {gone}",
           "late": f"was not made in {PLAN_WAIT_S // 60} min (stopped)", "another n": "has 3 shards, not 2"}[how]
    assert got == Verdict(INFRA, (), (Failed(f"the run beside its check registered no run: its auto plan {why}", f"{sha}:no run",
                                             frozenset(), launch=True),))
    assert stopped == ([(7001, signal.SIGTERM)] if how == "late" else []) and h.posted == []
    assert not Path(rec["plan"]["out"]).exists() and not Path(rec["plan"]["dir"]).exists()
    assert judge(h.d, json.loads(json.dumps(rec))) == got and rec["verdict"]["state"] == INFRA


@pytest.mark.parametrize("made", [False, True])
def test_abandon_gives_up_a_plan_still_being_made_and_keeps_one_its_launching_shards_send(world, monkeypatch, tmp_path, made):
    """A candidate dropped while its plan is made launches no shard: the plan's directories go, so its job writes no plan.  Once
    made, its shards' launches send its file, which stays until each has its run ids."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, h.got = "m1,m2", {"dir": str(tmp_path / "launch"), "pid": 1}
    plans = Plans(h.d, tmp_path)
    rec = start(h.d, sha, base, shards="auto:2")
    if made:
        plans.answers[rec["plan"]["out"]] = (_plan_doc(2), None)
        assert judge(h.d, rec) == Verdict(PENDING) and len(h.posted) == 2 and "made" in rec["plan"]
    abandon(rec)
    assert (Path(rec["plan"]["out"]) / AUTO_PLAN).is_file() == made and not Path(rec["plan"]["dir"]).exists()
    abandon({"ids": ["r-1"], "tip": sha})


# -- carry: a check replacing dropped candidates' checks


def _handed() -> dict[str, str]:
    """The environment `landing.train_launch` hands train.sh: this process's, whole."""
    return dict(os.environ)


def _carry(h: Beside, monkeypatch) -> tuple[set[str], list[str | None]]:
    """The runs whose records the store holds (`left`), and what the environment named (`CARRY_ENV`) as each launch returned
    (`Landing._started`, which reads every launch's run ids)."""
    published, named = set(), []
    monkeypatch.setattr("research.vqueue_slim.left", lambda d, rid: rid in published)
    h.d._started = lambda got: named.append(_handed().get(CARRY_ENV)) or Landing._started(got)
    return published, named


@pytest.mark.parametrize("shards", [0, 3])
def test_a_check_replacing_dropped_ones_waits_for_their_records_then_launches_naming_them(world, monkeypatch, shards):
    """A check replacing the runs of dropped candidates' checks (``after``) launches nothing while the store lacks any one's
    record: its record waits, pending, across saves; the `judge` that finds every record launches it, ``at`` then, each launch
    naming the runs (`CARRY_ENV`), which leave the environment with it."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on = "m1,m2,m3"
    published, named = _carry(h, monkeypatch)
    after = {"r-b": h.clock - 30, "r-a": h.clock - 10}
    rec = start(h.d, sha, base, shards=shards, after=after)
    assert (rec["ids"], rec["carry"], rec["wait"]["runs"], h.posted) == ([], ["r-a", "r-b"], after, [])
    assert world.logs[-1].endswith(f": waiting for the records of r-a r-b, whose passes it reuses, at most "
                                   f"{CARRY_WAIT_S // 60} min after their cancel"), world.logs
    published.add("r-a")
    h.clock += 60
    rec = json.loads(json.dumps(rec))
    assert judge(h.d, rec) == Verdict(PENDING) and h.posted == [] and "wait" in rec
    published.add("r-b")
    h.clock += 1
    assert judge(h.d, rec) == Verdict(PENDING)
    n = max(shards, 1)
    assert len(h.posted) == n and named == ["r-a,r-b"] * n and CARRY_ENV not in _handed()
    assert ("wait" in rec, rec["at"], len(rec["ids"]), "carry_without" in rec) == (False, h.clock, n, False)
    h.run_state.update({i: ("running", None, None) for i in rec["ids"]})
    assert judge(h.d, json.loads(json.dumps(rec))) == Verdict(PENDING) and len(h.posted) == n, "it launches once"


@pytest.mark.parametrize("shards", [0, 3])
def test_a_check_waits_at_most_carry_wait_s_after_a_cancel_then_launches_without_that_runs_passes(world, monkeypatch, shards):
    """The wait is bounded: `CARRY_WAIT_S` after a run's cancel the check launches without its record, still naming it, and
    its record and log say whose passes it went without (``carry_without``)."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on = "m1,m2,m3"
    published, named = _carry(h, monkeypatch)
    rec = start(h.d, sha, base, shards=shards, after={"r-a": h.clock - 20, "r-b": h.clock})
    published.add("r-b")
    h.clock += CARRY_WAIT_S - 21
    assert judge(h.d, rec) == Verdict(PENDING) and h.posted == []
    h.clock += 1
    assert judge(h.d, rec) == Verdict(PENDING) and named == ["r-a,r-b"] * max(shards, 1)
    assert rec["carry_without"] == ["r-a"] and "wait" not in rec and rec["at"] == h.clock
    assert world.logs[-1].endswith(f"; without the passes of r-a, whose records weren't in the store {CARRY_WAIT_S // 60} min "
                                   "after their cancel"), world.logs


@pytest.mark.parametrize("how", ["left", "late", "none"])
def test_a_check_launches_at_once_when_nothing_it_replaces_is_awaited(world, monkeypatch, how):
    """Every record already in the store, or every cancel `CARRY_WAIT_S` old, launches at once, ``carry`` naming the runs
    (the late one in ``carry_without``); no ``after`` names no run and keeps no ``carry``."""
    h, base, sha, _ = _harness(world, monkeypatch)
    published, named = _carry(h, monkeypatch)
    published.add("r-a")
    after = {"left": {"r-a": h.clock}, "late": {"r-z": h.clock - CARRY_WAIT_S}, "none": None}[how]
    rec = start(h.d, sha, base, after=after)
    assert rec["ids"] == ["r-post-0"] and "wait" not in rec
    assert named == [{"left": "r-a", "late": "r-z", "none": None}[how]]
    assert (rec.get("carry"), rec.get("carry_without")) == {"left": (["r-a"], None), "late": (["r-z"], ["r-z"]),
                                                            "none": (None, None)}[how]


def test_a_launch_names_the_runs_it_carries_by_the_setting_check_py_reads_and_the_next_launch_names_none(world, monkeypatch):
    """`CARRY_ENV` is the setting `check.carried_packs` reads, which settings.py declares under this name; a launch that
    carries nothing, after one that did, names nothing, though its launch failed."""
    assert CARRY_ENV == "TRAIN_CARRY_FROM"
    h, base, sha, _ = _harness(world, monkeypatch)
    published, named = _carry(h, monkeypatch)
    published.add("r-a")
    h.got = ([], "train.sh: no slot")
    assert start(h.d, sha, base, after={"r-a": h.clock}) is None
    h.got = None
    start(h.d, sha, base)
    assert named == ["r-a", None] and CARRY_ENV not in _handed()


def test_an_auto_plan_waits_then_is_made_and_each_of_its_shards_names_the_runs_it_carries(world, monkeypatch, tmp_path):
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    published, named = _carry(h, monkeypatch)
    plans = Plans(h.d, tmp_path)
    rec = start(h.d, sha, base, shards="auto:2", after={"r-a": h.clock})
    assert "wait" in rec and plans.asked == []
    published.add("r-a")
    assert judge(h.d, rec) == Verdict(PENDING) and len(plans.asked) == 1 and h.posted == []
    plans.answers[rec["plan"]["out"]] = (_plan_doc(2), None)
    assert judge(h.d, json.loads(json.dumps(rec))) == Verdict(PENDING) and named == ["r-a", "r-a"]


@pytest.mark.parametrize("shards", [1, 3, "auto:2"])
def test_a_check_leaving_suites_to_its_base_s_names_it_to_each_launch_and_its_record_says_whose(world, monkeypatch, tmp_path,
                                                                                                shards):
    """``suites_from``, the candidate the check is built on: each launch names it by the setting `check.lender` reads
    (`LEND_ENV`, which settings.py declares under this name), an auto plan's shards as they launch, and the next launch
    names none; the record says whose check answers for the suites it leaves out (``suites_from``).  Only the check that
    gates takes one, and only its own base."""
    assert LEND_ENV == "TRAIN_SUITES_FROM"
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, named, plans = "m1,m2,m3", [], Plans(h.d, tmp_path)
    h.d._started = lambda got: named.append(_handed().get(LEND_ENV)) or Landing._started(got)
    rec = start(h.d, sha, base, shards=shards, suites_from=base)
    assert (rec["suites_from"], rec["gate"]) == (base, CHECK) and LEND_ENV not in _handed()
    assert any(f"as candidate {sha[:12]}'s check, the suites keyed as in {base[:12]} its check's: " in x for x in world.logs)
    if shards == "auto:2":
        assert named == []
        plans.answers[rec["plan"]["out"]] = (_plan_doc(2), None)
        assert judge(h.d, json.loads(json.dumps(rec))) == Verdict(PENDING)
    assert named == [base] * (2 if shards == "auto:2" else shards) and LEND_ENV not in _handed()
    named.clear()
    assert "suites_from" not in start(h.d, sha, base, shards=1) and named == [None]
    with pytest.raises(ValueError, match="only the check that gates"):
        start(h.d, sha, base, suites_from=base)
    with pytest.raises(ValueError, match="only the check that gates"):
        start(h.d, sha, base, shards=1, suites_from=sha)


def test_a_check_leaves_no_suite_to_its_base_s_under_a_deselect_list(world, monkeypatch, tmp_path):
    """Under the loop's deselect list two checks may run different tests of one suite, so a check launched with one names no
    lender, and its record says it left tests out (``deselect``), which keeps it from lending (`lends_suites`)."""
    h, base, sha, _ = _harness(world, monkeypatch)
    named, listed = [], tmp_path / "deselect"
    h.d._started = lambda got: named.append(_handed().get(LEND_ENV)) or Landing._started(got)
    listed.write_text("tools/x/tests/test_x.py::test_slow\n")
    rec = start(h.d, sha, base, shards=1, deselect=listed, suites_from=base)
    assert named == [None] and "suites_from" not in rec and rec["deselect"] is True
    listed.unlink()
    rec = start(h.d, sha, base, shards=1, deselect=listed, suites_from=base)
    assert named == [None, base] and rec["suites_from"] == base and "deselect" not in rec


def test_a_check_lends_its_suites_only_while_it_and_main_s_answer_for_both_suite_steps(world, monkeypatch, tmp_path):
    """`lends_suites`: the check that gates, judged on pytest and lean-suites, lends them while the check of `main` keeps a
    verdict that passed both.  Not the run beside a graph2 check, not a check launched under a deselect list, not where a
    suite step gates nothing or the candidate's policy isn't its base's (an allowance its check is judged without), and
    not while `main`'s check keeps no verdict or one that failed a suite step: a candidate above lands on that failure
    as inherited, and a check that left the suite out would record the step passed."""
    h, base, sha, _ = _harness(world, monkeypatch)
    green = start(h.d, base, base, shards=1)
    _slim(h, tmp_path)
    assert judge(h.d, green) == Verdict(PASS) and {"pytest", "lean-suites"} <= set(green["verdict"]["passed"])
    rec = start(h.d, sha, base, shards=1)
    assert lends_suites(h.d, rec, green)
    assert not lends_suites(h.d, None, green) and not lends_suites(h.d, start(h.d, sha, base), green)
    assert not lends_suites(h.d, {**rec, "deselect": True}, green)
    assert not lends_suites(h.d, rec, None) and not lends_suites(h.d, rec, start(h.d, base, base, shards=1)), "no verdict kept"
    red = json.loads(json.dumps(green))
    red["verdict"]["passed"] = [s for s in red["verdict"]["passed"] if s != "pytest"]
    assert not lends_suites(h.d, rec, red)
    other = world.change({"tools/check/policy.toml": _policy(("suite x", "ci", LIVE), off_gate=OFF)})
    _git(h.q.workdir, "fetch", "-q", "origin", f"refs/dev/{other}")
    assert not lends_suites(h.d, start(h.d, other, base, shards=1), green), "its policy isn't its base's"
    h.d.warn_steps = ("lean-suites",)
    assert not lends_suites(h.d, rec, green)


def test_a_check_that_left_suites_to_another_passes_only_once_that_one_passed_both_suite_steps(world, monkeypatch, tmp_path):
    """`borrowed`: the check that left suites to its base's (``suites_from``) never passes on its own steps alone.  While
    that check keeps no verdict a pass is pending and a fail not ended; once it passed both suite steps the verdict is the
    check's own.  A record that never will answer (`answers_suites`: it failed a suite step or ended in infra, ran under
    a deselect list, or is no check that gates, as a quick tier's isn't whatever it says it passed) holds it the same way,
    for the loop to start it again.  A check that left none out is never held."""
    h, base, sha, _ = _harness(world, monkeypatch)
    lender = start(h.d, base, base, shards=1)
    rec = start(h.d, sha, base, shards=1, suites_from=base)
    _slim(h, tmp_path)
    own = judge(h.d, rec)
    red = Verdict(FAIL, (_failed(h, base, sha, "circuit-check"),), ended=True)
    assert own == Verdict(PASS) and answers_suites(lender) is None and answers_suites(None) is None
    for source in (None, lender):
        assert borrowed(own, rec, source) == Verdict(PENDING) and borrowed(red, rec, source) == replace(red, ended=False)
    passed = {**lender, "verdict": {"state": PASS, "passed": ["pytest", "lean-suites", "lean-audit"]}}
    assert answers_suites(passed) is True and borrowed(own, rec, passed) == own and borrowed(red, rec, passed) == red
    never = [{**passed, "verdict": {"state": FAIL, "passed": ["lean-suites"], "failed": []}},
             {**passed, "verdict": {"state": INFRA}}, {**passed, "deselect": True}, {**passed, "gate": "quick"},
             {k: v for k, v in passed.items() if k != "gate"}]
    for source in never:
        assert answers_suites(source) is False and borrowed(own, rec, source) == Verdict(PENDING)
        assert not lends_suites(h.d, start(h.d, sha, base, shards=1), source)
    plain = start(h.d, sha, base, shards=1)
    assert borrowed(own, plain, None) == own and borrowed(own, plain, never[0]) == own and borrowed(own, None, None) == own


def test_a_check_that_waited_and_then_registered_no_run_is_infra_kept(world, monkeypatch):
    h, base, sha, _ = _harness(world, monkeypatch)
    published, _ = _carry(h, monkeypatch)
    h.got = ([], "train.sh: no slot")
    rec = start(h.d, sha, base, after={"r-a": h.clock})
    published.add("r-a")
    got = judge(h.d, rec)
    assert got.state == INFRA and got.infra[0].task.endswith("registered no run: train.sh: no slot"), got
    assert rec["verdict"]["state"] == INFRA and judge(h.d, rec) == got and len(h.posted) == 1


def test_a_check_replaces_the_runs_the_loop_cancelled_for_a_candidate_sharing_a_member_in_the_last_carry_wait_s():
    """Of the loop's lines, a drop's or a launched drop's (`Loop._launched`) cancel of a check in the last `CARRY_WAIT_S` of a
    candidate sharing a member: every run it names (one whose cancel failed among them) but one `KEEP_RUNS` left running,
    each by its first such line; not a records run's, nor a line without a time."""
    from research.vqueue_loop import stamp

    now = 1_800_000_000.0
    lines = [{"action": "drop", "at": stamp(now - CARRY_WAIT_S - 1), "members": [2], "beside_cancelled": ["r-old"]},
             {"action": "drop", "at": stamp(now - 100), "members": [1, 2], "beside_cancelled": ["r-1", "r-kept", "r-stuck"],
              "beside_cancel_failed": {"r-kept": "left running: /data/keep names it", "r-stuck": "cancel exited 1"}},
             {"action": "drop", "at": stamp(now - 50), "members": [3], "beside_cancelled": ["r-other"]},
             {"action": "slim", "at": stamp(now - 40), "members": [2], "dropped": True, "beside_cancelled": ["r-late", "r-1"]},
             {"action": "drop", "at": stamp(now - 30), "members": [2], "records_cancelled": ["r-records"]},
             {"action": "drop", "at": "a while ago", "members": [2], "beside_cancelled": ["r-bad"]}]
    assert replaced(lines, [2, 4], now) == {"r-1": now - 100, "r-stuck": now - 100, "r-late": now - 40}
    assert replaced(lines, [5], now) == {} == replaced([], [2], now)


def test_a_rebuild_replaces_the_runs_of_the_candidates_it_rebuilds_whatever_their_age():
    from research.vqueue_loop import stamp

    now = 1_800_000_000.0
    lines = [{"action": "drop", "sha": "c0", "at": stamp(now - 5000), "members": [1], "beside_cancelled": ["r-c0"]},
             {"action": "drop", "sha": "c1", "at": stamp(now - 600), "members": [2, 3],
              "beside_cancelled": ["r-c1", "r-kept"], "beside_cancel_failed": {"r-kept": "left running: /data/keep names it"}},
             {"action": "drop", "sha": "c9", "at": stamp(now - 600), "members": [2], "beside_cancelled": ["r-c9"]},
             {"action": "drop", "sha": "c1", "at": "a while ago", "members": [2], "beside_cancelled": ["r-bad"]}]
    assert replaced(lines, [2], now, ["c1", "c0"]) == {"r-c0": now - 5000, "r-c1": now - 600}
    assert replaced(lines, [2], now) == {} == replaced(lines, [2], now, ["c7"])


def test_a_check_keeps_each_shards_machines_whose_run_took_a_slot_and_never_forgets_one():
    """``took``: per shard (the whole run as one), the machines of its runs running or ended having run, not a twin waiting in
    a machine's line, one that never started there or one stopped for a sibling, nor a run whose machine isn't read; kept
    once seen, as a drop's cancel ends them all alike; none while no run took a slot."""
    rec = {"ids": ["a", "a2", "a3", "b", "c", "c2"], "groups": [["a", "a2", "a3"], ["b"], ["c", "c2"]]}
    _took(rec, {"a": ("waiting", None, None, None, "m1"), "a2": ("running", None, None, None, "m2"),
                "a3": ("done", NOT_STARTED, None, None, "m3"), "b": ("done", SIGTERM_RC, None, None, "m1"),
                "c": ("failed", 1, None, None, "m3"), "c2": ("running", None, None)})
    assert rec["took"] == [["m2"], [], ["m3"]]
    _took(rec, {r: ("cancelled", SIGTERM_RC, None, None, "m4") for r in rec["ids"]})
    assert rec["took"] == [["m2"], [], ["m3"]]
    whole = {"ids": ["w", "w2"]}
    _took(whole, {"w": ("waiting", None, None, None, "m1"), "w2": ("waiting", None, None, None, "m2")})
    assert "took" not in whole
    _took(whole, {"w": ("running", None, None, None, "m1"), "w2": ("waiting", None, None, None, "m2")})
    assert whole["took"] == [["m1"]]


def test_a_rebuild_prefers_each_shards_machines_its_dropped_predecessors_took_the_latest_drop_first():
    """Of the drops `replaced` reads (the last `CARRY_WAIT_S`, a candidate sharing a member), each shard's machines their checks
    took (``beside_took``), the latest drop's first, each machine once; none without such a drop."""
    from research.vqueue_loop import stamp

    now = 1_800_000_000.0
    lines = [{"action": "drop", "at": stamp(now - CARRY_WAIT_S - 1), "members": [2], "beside_took": [["m9"], ["m9"], ["m9"]]},
             {"action": "drop", "at": stamp(now - 100), "members": [1, 2], "beside_took": [["m1", "m3"], [], ["m2"]]},
             {"action": "drop", "at": stamp(now - 50), "members": [3], "beside_took": [["m8"]]},
             {"action": "drop", "at": stamp(now - 30), "members": [2], "beside_took": [["m3"], ["m4"]]},
             {"action": "drop", "at": "a while ago", "members": [2], "beside_took": [["m7"]]}]
    assert preferred(lines, [2, 4], now) == [["m3", "m1"], ["m4"], ["m2"]]
    assert preferred(lines, [5], now) == [] == preferred([], [2], now)


def test_a_run_has_left_its_passes_once_the_store_holds_its_attempt():
    """`check.run_packs` finds a run's packs through its attempt, which custody publishes once it ended; a store that can't
    answer, or none, finds none."""
    class Store:
        def get_attempt(self, rid):
            if rid == "r-away":
                raise RuntimeError("the store is away")
            return {"id": rid} if rid == "r-done" else None

    d = SimpleNamespace(q=SimpleNamespace(store=Store()))
    assert [left(d, r) for r in ("r-done", "r-running", "r-away")] == [True, False, False]
    assert not left(SimpleNamespace(q=SimpleNamespace()), "r-done")


@pytest.mark.parametrize("how", ["left", "late"])
def test_the_loops_rebuild_after_a_drop_waits_for_the_cancelled_shards_records_then_launches_naming_them(env, monkeypatch,
                                                                                                        how):
    """The loop under the check that gates, on `test_vqueue_loop`'s fakes (`Runs`: a run's record is in once it ended): the lower candidate fails, so the upper one is
    dropped with it while its shards run, and its member, built again on `main`, launches nothing while their records are
    out: its line's record waits naming them.  A later tick launches it once they ended (``left``), or the first past
    `CARRY_WAIT_S` after the cancel without them (``late``), each shard naming every one."""
    main = env.main()
    env.put(1, {"pkg/tests/test_x.py": "def test_new():\n    assert False\n"})
    env.put(2, {"b.txt": "1\n"})
    loop, runs = _check(env, monkeypatch, batch=1, depth=2)
    named, d = [], loop.world.slim_driver()
    d._started = lambda got: named.append((got[0][0], _handed().get(CARRY_ENV))) or Landing._started(got)
    lower = loop.tick()[1]["sha"]
    upper = loop.tick()[0]["sha"]
    commit = {f"c-{n}": c for n, (c, *_) in enumerate(runs.launches, 1)}
    replaced_ids = sorted(rid for rid, c in commit.items() if c == upper)
    runs.end(main)
    runs.end(lower, 3, "pytest", rows=(_loop_row(NEW),))
    frozen, reads = loop.now, itertools.count()
    loop.now = lambda: frozen() + next(reads)              # the drop's line is older than the rebuild's start
    logged = loop.tick()
    loop.now = frozen
    assert sorted(next(r for r in logged if r["action"] == "drop" and r["sha"] == upper)["beside_cancelled"]) == replaced_ids
    rebuilt = next(r for r in logged if r["action"] == "build")["sha"]
    waits = next(r for r in logged if r["action"] == "slim" and r["sha"] == rebuilt)["record"]
    assert (waits["carry"], sorted(waits["wait"]["runs"]), waits["ids"]) == (replaced_ids, replaced_ids, [])
    assert not [rid for rid, _ in named if commit[rid] == rebuilt]
    if how == "left":
        runs.end(upper)
    else:
        env.clock += CARRY_WAIT_S + 60
    loop.tick()
    commit = {f"c-{n}": c for n, (c, *_) in enumerate(runs.launches, 1)}
    assert [x for rid, x in named if commit[rid] == rebuilt] == [",".join(replaced_ids)] * 3
    rec = [r for r in env.lines() if r["action"] == "slim" and r["sha"] == rebuilt][-1]["record"]
    assert "wait" not in rec and len(rec["ids"]) == 3
    assert rec.get("carry_without") == (replaced_ids if how == "late" else None)


def test_the_loops_rebuild_after_a_drop_launches_each_shard_on_the_machine_its_dropped_shard_took_first(env, monkeypatch):
    """The loop under the check that gates, on `test_vqueue_loop`'s fakes: the upper candidate's shards run each on a machine
    not its own (`Runs`' states name it), so its record keeps them (``took``) and its drop's line too (``beside_took``) when
    the lower one fails; its member, built again on `main`, launches each shard on its set with that machine first, where the
    dropped shard's passes are kept, and the rest after, so a shard whose machine is busy takes another at once."""
    main = env.main()
    env.put(1, {"pkg/tests/test_x.py": "def test_new():\n    assert False\n"})
    env.put(2, {"b.txt": "1\n"})
    loop, runs = _check(env, monkeypatch, batch=1, depth=2)
    lower = loop.tick()[1]["sha"]
    upper = loop.tick()[0]["sha"]
    mine = [f"c-{n}" for n, (c, *_) in enumerate(runs.launches, 1) if c == upper]
    for rid, m in zip(mine, ("m3", "m1", "m2")):
        runs.state[rid] = ("running", None, None, None, m)
    runs.end(main)
    runs.end(lower, 3, "pytest", rows=(_loop_row(NEW),))
    frozen, reads = loop.now, itertools.count()
    loop.now = lambda: frozen() + next(reads)
    logged = loop.tick()
    loop.now = frozen
    assert next(r for r in logged if r["action"] == "drop" and r["sha"] == upper)["beside_took"] == [["m3"], ["m1"], ["m2"]]
    rebuilt = next(r for r in logged if r["action"] == "build")["sha"]
    assert next(r for r in logged if r["action"] == "slim" and r["sha"] == rebuilt)["record"]["prefer"] == [["m3"], ["m1"], ["m2"]]
    runs.end(upper)
    loop.tick()
    assert [m for c, m, *_ in runs.launches if c == rebuilt] == ["m3,m1,m2", "m1,m2,m3", "m2,m3,m1"]
    assert [m for c, m, *_ in runs.launches if c == upper] == shard_machines("m1,m2,m3", 3)


@pytest.mark.parametrize("red, state", [("circuit-check", PASS), ("ratchet-gate", PASS),
                                        ("flock-rust-tests", FAIL), ("preflight-lock", FAIL)])
def test_the_check_that_gates_is_judged_on_the_steps_main_waits_for_at_its_base(world, monkeypatch, tmp_path, red, state):
    """Every step `main` waits for at the base gates, the preflights among them: not one policy.toml takes off the gate there
    (circuit-check) or drive.toml's warn step (ratchet-gate), and lean-agreement, which its launch skipped by name and its
    run ran and passed.  The candidate's own policy.toml takes flock-rust-tests off the gate, and it fails on it
    all the same."""
    h, base, sha, _ = _harness(world, monkeypatch, off_gate=("circuit-check",), change={
        "tools/check/policy.toml": _policy(off_gate=("circuit-check", "flock-rust-tests"))})
    h.d.warn_steps = ("ratchet-gate",)
    rec = start(h.d, sha, base, shards=1)
    _slim(h, tmp_path, **{red.replace("-", "_"): "error: it failed\n"})
    got = judge(h.d, rec)
    assert got.state == state and [f.task for f in got.failed] == [f"step {red}"] * (state == FAIL)
    assert rec["skip"] == ["lean-agreement"]
    gates = [s for s in (*PREFLIGHTS, *AFTER_LANDING) if s not in ("circuit-check", "ratchet-gate")]
    if red not in PREFLIGHTS:
        assert sorted(rec["verdict"]["passed"]) == sorted(s for s in gates if s != red or state == PASS)


def test_the_check_that_gates_names_each_test_of_a_logs_short_summary_by_its_whole_id(world, monkeypatch, tmp_path):
    """pytest's short summary prints a test's whole id, a parametrized one's spaces among it, then ` - ` and its error: the
    failure names each test by all of it, so two cases of one test that differ past a space are two tests."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=1)
    _slim(h, tmp_path, preflight_lints="FAILED tests/test_x.py::test_y[a b] - KeyError: 'k'\nFAILED tests/test_x.py::test_y[a c]\n"
                                       "ERROR tests/test_z.py - ImportError: no module named z\n")
    (f,) = judge(h.d, rec).failed
    assert (f.task, f.tests) == ("step preflight-lints", {"tests/test_x.py::test_y[a b]", "tests/test_x.py::test_y[a c]",
                                                          "tests/test_z.py"})


#: suite pkg's report row: one test failed, and nothing more
PKG = {"name": "pkg", "suite": "pkg", "status": "failed", "failed_tests": [TEST], "beyond_tests": False, "log": "/x/suites/pkg.log"}


@pytest.mark.parametrize("at", ["base", "candidate", "unbased"])
def test_the_check_that_gates_passes_a_failure_only_an_allowance_at_its_base_covers(world, monkeypatch, tmp_path, at):
    """An unexpired allowance of policy.toml at the base covers a suite's failure as drive's covers it on `checked`, but the
    candidate's own (it adds the allowance) never covers its own failure: that fails it, on the suite's test.  A record
    with no base reads the candidate's."""
    allowing = {"tools/check/policy.toml": _policy((f"suite pkg::{TEST}", "ci", LIVE), off_gate=OFF)}
    h, base, sha, _ = _harness(world, monkeypatch, tree=allowing if at == "base" else None,
                               change=None if at == "base" else allowing)
    rec = start(h.d, sha, base, shards=1)
    if at == "unbased":
        rec["base"] = None
    (_slim(h, tmp_path, pytest="") / "suites.json").write_text(json.dumps([PKG]))
    got = judge(h.d, rec)
    if at == "candidate":
        (f,) = got.failed
        assert (got.state, f.task, f.tests) == (FAIL, "step pytest", {f"pkg::{TEST}"})
        assert not h.d._only_allowed(rec, base) and h.d._only_allowed(rec)
    else:
        assert got == Verdict(PASS)


def _ended_remote(d: Path, final: tuple[str, ...] | None = None) -> None:
    """``d`` as the local copy of a remote run that ended, which a fetch begun after its end brought ``final``'s files to
    (`landing.FINAL`) when given."""
    from research.landing import FINAL

    (d / "remote.json").write_text(json.dumps({"remote_run_dir": f"/scratch/{d.name}", "machine": "m1"}))
    (d / "status.json").write_text(json.dumps({"state": "done", "rc": 1}))
    if final is not None:
        (d / FINAL).write_text(json.dumps({"names": list(final)}))


@pytest.mark.parametrize("rows", [True, False])
def test_a_failed_suite_step_with_no_suite_record_is_pending_until_the_runs_final_fetch(world, monkeypatch, tmp_path, rows):
    """lean-suites failed in an ended run whose copy holds no suite record of it: which suites failed, and whether an allowance
    at the base covers them, is unknown until a fetch begun after the run ended brings its suite reports, so the check is
    pending, its verdict unkept, never a fail.  Once that fetch brought them, it passes on the rows the allowance covers, and
    with none fails on the step's unnamed test."""
    from research.landing import EVIDENCE

    allowing = {"tools/check/policy.toml": _policy((f"suite pkg::{TEST}", "ci", LIVE), off_gate=OFF)}
    h, base, sha, _ = _harness(world, monkeypatch, tree=allowing)
    rec = start(h.d, sha, base, shards=1)
    d = _slim(h, tmp_path, lean_suites="")
    _ended_remote(d)
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec
    _ended_remote(d, ("steps.jsonl", "suites.json"))
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec
    if rows:
        (d / "suites-lean.json").write_text(json.dumps([PKG]))
    _ended_remote(d, EVIDENCE)
    got = judge(h.d, rec)
    if rows:
        assert got == Verdict(PASS) and "lean-suites" in rec["verdict"]["passed"]
    else:
        (f,) = got.failed
        k = key(h.q.workdir, sha, "lean-suites") or f"{sha}:lean-suites"
        assert (got.state, f.task, f.tests, got.ended) == (FAIL, "step lean-suites", {unnamed(k)}, True)


def test_a_failed_suite_step_with_no_suite_record_fails_the_check_early_only_once_its_shard_s_final_fetch(
        world, monkeypatch, tmp_path):
    """A shard still runs circuit-check and an ended one failed pytest with no suite record of it in its copy: the check is
    pending, not failed early, until a fetch begun after that shard ended brings its suite reports; with none there then,
    it fails on pytest's unnamed test."""
    from research.landing import EVIDENCE

    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((3, "circuit-check"),), failed=((2, "pytest"),))
    _ended_remote(h.evidence[1])
    assert judge(h.d, rec) == Verdict(PENDING) and "early" not in rec and "verdict" not in rec
    _ended_remote(h.evidence[1], EVIDENCE)
    (f,) = judge(h.d, rec).failed
    k = key(h.q.workdir, sha, "pytest") or f"{sha}:pytest"
    assert (f.task, f.tests) == ("step pytest", {unnamed(k)}) and rec["early"]["state"] == FAIL


@pytest.mark.parametrize("own", [False, True])
def test_a_check_killed_on_what_only_the_candidates_own_allowance_covers_is_infra(world, monkeypatch, tmp_path, own):
    """A kill (a step's exit 137, on a suite that names no test) is the machine's fault unless an allowance at the base covers
    every failure: then the check passes; covered only by the candidate's own allowance, it is infra, to run again."""
    allowing = {"tools/check/policy.toml": _policy(("suite pkg", "ci", LIVE), off_gate=OFF)}
    h, base, sha, _ = _harness(world, monkeypatch, tree=None if own else allowing, change=allowing if own else None)
    rec = start(h.d, sha, base, shards=1)
    d = _slim(h, tmp_path, pytest="Killed\n")
    _rewrite(d, pytest={"rc": 137})
    (d / "suites.json").write_text(json.dumps([{**PKG, "failed_tests": []}]))
    got = judge(h.d, rec)
    if own:
        assert got.state == INFRA and got.infra[0].task.endswith("was killed (done rc=1)"), got
    else:
        assert got == Verdict(PASS)


def _shards_now(h: Beside, tmp_path, running: tuple[tuple[int, str], ...] = (),
                failed: tuple[tuple[int, str], ...] = ()) -> None:
    """The three shards of the newest check that gates (`r-post-N`), each holding the preflights and its steps of `PLAN`, as
    they are now: each step passed, but each (shard, step) of ``running``, which runs (its live record says so, and its
    run's state), and of ``failed``, which failed with an error line; a shard with no step running ended, exit 1 when it
    failed one."""
    from research.landing import LIVE as LIVE_FILE, PREFLIGHT, failing

    h.evidence = []
    for k, steps in enumerate(PLAN, 1):
        rid = f"r-post-{len(h.posted) - len(PLAN) + k - 1}"
        (d := tmp_path / rid).mkdir(parents=True, exist_ok=True)
        rows = [{"step": s, "status": "failed", "rc": 1, "log": f"{s}.log"} if (k, s) in failed else {"step": s, "status": "passed"}
                for s in (*PREFLIGHT, *steps) if (k, s) not in running]
        for r in rows:
            if r["status"] == "failed":
                (d / r["log"]).write_text("error: it failed\n")
        (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        runs = [s for j, s in running if j == k]
        (d / LIVE_FILE).write_text(json.dumps({"schema": "check-live/v1", "state": "running" if runs else "passed",
                                               "steps": [*({"step": r["step"], "state": r["status"]} for r in rows),
                                                         *({"step": s, "state": "running"} for s in runs)]}))
        h.run_state[rid] = ("running", None, None, failing(d)) if runs else ("done", int(any(r["status"] == "failed" for r in rows)),
                                                                          None)
        h.evidence.append(d)


def test_the_check_that_gates_passes_once_each_step_it_judges_passed_in_every_shard_while_one_runs_circuit_check(
        world, monkeypatch, tmp_path):
    """circuit-check is off the merge gate, so it holds no pass: two shards ended passing every step, and the third passed
    each step it holds that the check is judged on and still runs circuit-check.  The check passes, kept with the steps it
    passed, and nothing is cancelled; what circuit-check failed is read only once its run ended, the pass kept as it was."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((3, "circuit-check"),))
    assert judge(h.d, rec) == Verdict(PASS) and rec["still_running"] and not h.cancelled
    assert "circuit-check" not in rec["verdict"]["passed"] and {"pytest", "lean-audit", "preflight-lints"} <= {
        *rec["verdict"]["passed"]}
    assert failures(h.d, rec, "circuit-check") is None
    _shards_now(h, tmp_path, failed=((3, "circuit-check"),))
    assert judge(h.d, rec) == Verdict(PASS) and "still_running" not in rec and not h.cancelled
    assert failures(h.d, rec, "circuit-check") == {"circuit-check": "circuit-check failed, its log naming no failure"}


@pytest.mark.parametrize("step", [(1, "lean-audit"), (2, "pytest"), (3, "pytest")])
def test_the_check_that_gates_stays_pending_while_a_step_it_judges_runs_in_a_shard_that_holds_it(world, monkeypatch, tmp_path,
                                                                                                   step):
    """A step the check is judged on still runs in a shard holding it (pytest's suites are split over two shards, and one
    passed its part), beside circuit-check: the check is pending, its verdict unkept; once that step passed there, it passes
    while circuit-check runs on."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=(step, (3, "circuit-check")))
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec and "still_running" not in rec
    _shards_now(h, tmp_path, running=((3, "circuit-check"),))
    assert judge(h.d, rec) == Verdict(PASS) and rec["still_running"]


@pytest.mark.parametrize("unfetched", [1, 3])
def test_the_check_that_gates_stays_pending_while_a_shard_s_dir_isn_t_fetched(world, monkeypatch, tmp_path, unfetched):
    """Every step the check is judged on passed in each shard and the first still runs circuit-check, but one shard's run
    dir wasn't fetched: the running one's, or the third's, which ended and whose one step judged (pytest) the second shard
    passed too.  What it holds is unread, so the check is pending, its verdict unkept; fetched, the same shard lets it
    pass."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((1, "circuit-check"),))
    every = h.evidence
    h.evidence = [d for k, d in enumerate(every, 1) if k != unfetched]
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec and "still_running" not in rec
    h.evidence = every
    assert judge(h.d, rec) == Verdict(PASS) and rec["still_running"]


def test_the_check_that_gates_stays_pending_while_a_running_shard_s_live_record_names_only_the_preflights(
        world, monkeypatch, tmp_path):
    """The third shard passed its preflights and its live record names nothing else yet, so its plan (pytest's other
    suites among it) is unknown: though pytest passed in the second shard and every other step the check is judged on
    passed, the check is pending; once that record names the shard's whole plan, circuit-check still running, it passes."""
    from research.landing import LIVE as LIVE_FILE, PREFLIGHT

    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((3, "circuit-check"),))
    d = h.evidence[2]
    planned = (d / "steps.jsonl").read_text(), (d / LIVE_FILE).read_text()
    (d / "steps.jsonl").write_text("".join(json.dumps({"step": s, "status": "passed"}) + "\n" for s in PREFLIGHT))
    (d / LIVE_FILE).write_text(json.dumps({"schema": "check-live/v1", "state": "running",
                                           "steps": [{"step": s, "state": "passed"} for s in PREFLIGHT]}))
    assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec and "still_running" not in rec
    (d / "steps.jsonl").write_text(planned[0])
    (d / LIVE_FILE).write_text(planned[1])
    assert judge(h.d, rec) == Verdict(PASS) and rec["still_running"]


@pytest.mark.parametrize("allowed", [False, True])
def test_a_step_the_check_judges_failed_while_a_shard_runs_circuit_check_fails_it_and_one_an_allowance_covers_passes(
        world, monkeypatch, tmp_path, allowed):
    """Every other step the check is judged on passed and a shard still runs circuit-check: a suite of pytest failed in an
    ended shard fails the check at once, as before, never a pass; one an unexpired allowance at the base covers counts as
    passed, as at the end, and the check passes."""
    tree = {"tools/check/policy.toml": _policy((f"suite pkg::{TEST}", "ci", LIVE), off_gate=OFF)} if allowed else None
    h, base, sha, _ = _harness(world, monkeypatch, tree=tree)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((3, "circuit-check"),), failed=((2, "pytest"),))
    (h.evidence[1] / "suites.json").write_text(json.dumps([PKG]))
    got = judge(h.d, rec)
    if allowed:
        assert got == Verdict(PASS) and rec["still_running"] and "pytest" in rec["verdict"]["passed"]
    else:
        (f,) = got.failed
        assert (got.state, f.task, f.tests) == (FAIL, "step pytest", {f"pkg::{TEST}"})
        assert "verdict" not in rec and "still_running" not in rec and rec["early"]["state"] == FAIL


def _agreement(h: Beside, shard: int, status: str | None) -> None:
    """Shard ``shard`` of the newest check that gates (`_shards_now`) holding lean-agreement as check.py records it: ``status``
    (failed with a log naming no path, its run's exit 1 then if it ended; passed; skipped by name, as without the upstream
    build; stopped), or no record of it (None)."""
    from research.landing import LIVE as LIVE_FILE

    if status is None:
        return
    d = h.evidence[shard - 1]
    row = {"step": "lean-agreement", "status": status}
    if status == "failed":
        row |= {"rc": 1, "log": "lean-agreement.log"}
        (d / "lean-agreement.log").write_text("lean-agreement: the verifiers disagree on 3 of 40 vectors\n")
        if h.run_state[d.name][0] == "done":
            h.run_state[d.name] = ("done", 1, None)
    with (d / "steps.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    live = json.loads((d / LIVE_FILE).read_text())
    live["steps"].append({"step": "lean-agreement", "state": status})
    (d / LIVE_FILE).write_text(json.dumps(live))


@pytest.mark.parametrize("when", ["early", "ended"])
def test_a_lean_agreement_a_shard_ran_and_failed_fails_the_check_though_its_launch_skipped_it_by_name(
        world, monkeypatch, tmp_path, when):
    """check.py runs lean-agreement wherever the candidate's own tree says what it checks changed, whatever its launch asked:
    a launch that skipped it by name (``skip``) still waits for it while a shard runs it, and fails on a shard's red there,
    while another shard runs circuit-check and once every shard ended."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    assert rec["skip"] == ["lean-agreement"] and "lean-agreement" not in rec["steps"]
    if when == "early":
        _shards_now(h, tmp_path, running=((1, "lean-agreement"), (3, "circuit-check")))
        assert judge(h.d, rec) == Verdict(PENDING) and "verdict" not in rec and "still_running" not in rec
    _shards_now(h, tmp_path, running=((3, "circuit-check"),) if when == "early" else ())
    _agreement(h, 1, "failed")
    got = judge(h.d, rec)
    assert (got.state, [f.task for f in got.failed], got.ended) == (FAIL, ["step lean-agreement"], when == "ended")
    assert (rec["early"] if when == "early" else rec["verdict"])["state"] == FAIL


@pytest.mark.parametrize("held", [("skipped", "passed", None), ("skipped", None, None), ("stopped", "skipped", None),
                                  (None, None, None)])
def test_a_lean_agreement_its_launch_skipped_by_name_counts_only_where_a_shard_ran_it(world, monkeypatch, tmp_path, held):
    """A shard that skipped lean-agreement (check.py without the upstream build), stopped it or holds no record of it ran
    nothing there, and holds nothing: the check passes, the step among those it passed only where another shard ran and
    passed it."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path)
    for k, status in enumerate(held, 1):
        _agreement(h, k, status)
    assert judge(h.d, rec) == Verdict(PASS)
    assert ("lean-agreement" in rec["verdict"]["passed"]) == ("passed" in held)


@pytest.mark.parametrize("at", ["base", "candidate"])
def test_an_allowance_at_the_base_still_covers_the_red_it_names_beside_a_lean_agreement_its_launch_skipped_by_name(
        world, monkeypatch, tmp_path, at):
    """A shard ran lean-agreement, skipped by name at the launch, and passed it, and another failed a suite: an unexpired
    allowance at the base naming that suite's test covers it, and the check passes with both steps; the candidate's own
    allowance covers nothing, and the check fails on the suite alone."""
    allowing = {"tools/check/policy.toml": _policy((f"suite pkg::{TEST}", "ci", LIVE), off_gate=OFF)}
    h, base, sha, _ = _harness(world, monkeypatch, tree=allowing if at == "base" else None,
                               change=None if at == "base" else allowing)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, failed=((2, "pytest"),))
    (h.evidence[1] / "suites.json").write_text(json.dumps([PKG]))
    _agreement(h, 1, "passed")
    got = judge(h.d, rec)
    if at == "base":
        assert got == Verdict(PASS) and {"pytest", "lean-agreement"} <= {*rec["verdict"]["passed"]}
    else:
        (f,) = got.failed
        assert (got.state, f.task, f.tests) == (FAIL, "step pytest", {f"pkg::{TEST}"})
        assert "lean-agreement" in rec["verdict"]["passed"]


def test_the_run_beside_a_check_judges_a_lean_agreement_it_ran_though_its_launch_skipped_it_by_name(world, monkeypatch, tmp_path):
    """The run beside a candidate's check, whose launch left lean-agreement out, fails on a red of it that its records hold all
    the same, as the check that gates does."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base)
    d = _slim(h, tmp_path)
    assert "lean-agreement" in rec["skip"] and "lean-agreement" not in {st["step"] for st in step_records(d)}
    with (d / "steps.jsonl").open("a") as f:
        f.write(json.dumps({"step": "lean-agreement", "status": "failed", "rc": 1, "log": "lean-agreement.log"}) + "\n")
    (d / "lean-agreement.log").write_text("lean-agreement: the verifiers disagree on 3 of 40 vectors\n")
    h.run_state[d.name] = ("done", 1, None)
    assert judge(h.d, rec) == Verdict(FAIL, (_failed(h, base, sha, "lean-agreement"),), ended=True)


@pytest.mark.parametrize("case", ["pending", "early pass", "early fail", "pass", "fail"])
def test_the_check_that_gates_is_judged_the_same_on_a_ticks_reads_as_on_reads_afresh(world, monkeypatch, tmp_path, case):
    """Judged on a tick's reads (`Landing.reading`: each run read once, at once, every later state and evidence answered from
    that read), the check that gates reads as it does with each state and evidence read afresh: the same verdict and the
    same record, pending, passed or failed early while a shard runs, passed or failed once each ended; and each run's
    `EVIDENCE` read once."""
    import copy

    from research import landing
    from research.landing import EVIDENCE

    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    running = {"pending": ((1, "lean-audit"), (3, "circuit-check")), "pass": (), "fail": ()}.get(case, ((3, "circuit-check"),))
    _shards_now(h, tmp_path, running=running, failed=((2, "pytest"),) if "fail" in case else ())
    if "fail" in case:
        (h.evidence[1] / "suites.json").write_text(json.dumps([PKG]))
    dirs = {d.name: d for d in h.evidence}

    def row(rid: str) -> dict:
        st = h.run_state[rid]
        return {"state": st[0], "rc": st[1], "ended_utc": st[2], "dir": str(dirs[rid]), "remote": {"machine": "m1"}}

    def afresh_states(repo, ids):
        return {r: (row(r)["state"], row(r)["rc"], None, landing.failing(dirs[r]) if row(r)["state"] in ACTIVE else None, "m1")
                for r in ids}

    def judged(driver) -> tuple[Verdict, dict]:
        got = copy.deepcopy(rec)
        driver._ev = {}
        return judge(driver, got), got

    h.d.states, h.d.evidence = afresh_states, lambda repo, ids: [dirs[r] for r in ids if r in dirs]
    afresh = judged(h.d)
    asked = []
    h.d.reads = landing.Reads(read=lambda rid, names: asked.append((rid, names)) or (dirs[rid], row(rid)), node=lambda r: "m1")
    h.d.states, h.d.evidence = h.d.reads.states, h.d.reads.evidence
    with h.d.reading(rec["ids"]):
        ticked = judged(h.d)
    assert ticked == afresh
    assert {"pending": PENDING, "early pass": PASS, "early fail": FAIL, "pass": PASS, "fail": FAIL}[case] == afresh[0].state
    assert sorted(r for r, names in asked if names == EVIDENCE) == sorted(rec["ids"])
    assert len(asked) == len(set(asked)), "no run read twice for the same files"


@pytest.mark.parametrize("third", ["running", "ended"])
def test_a_shard_refused_at_its_prebuild_never_planned_its_steps_and_holds_no_pass(world, monkeypatch, tmp_path, third):
    """Shard 2 passed its preflights, then its C++ prebuild failed: check.py records a `prebuild` step and stops before it
    plans its groups, so its live record names none of its steps, and its part of pytest's suites never ran.  Shard 3 holds
    every step shard 2 would have (pytest, flock-rust-tests), all passed.  The check doesn't pass early while shard 3 runs
    circuit-check, and once every shard ended it is infra, never a pass."""
    from research.landing import LIVE as LIVE_FILE, PREFLIGHT

    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=3)
    _shards_now(h, tmp_path, running=((3, "circuit-check"),) if third == "running" else ())
    refused, other = h.evidence[1], h.evidence[2]
    rows = [*({"step": s, "status": "passed"} for s in PREFLIGHT),
            {"step": "prebuild", "status": "failed", "rc": 2, "log": "prebuild.log", "detail": "refused: prebuild exited 2"}]
    (refused / "prebuild.log").write_text("error: g++ died\n")
    (refused / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (refused / LIVE_FILE).write_text(json.dumps({"schema": "check-live/v1", "state": "failed",
                                                 "steps": [{"step": r["step"], "state": r["status"]} for r in rows]}))
    h.run_state[refused.name] = ("done", 1, None)
    with (other / "steps.jsonl").open("a") as f:
        f.write(json.dumps({"step": "flock-rust-tests", "status": "passed"}) + "\n")
    live = json.loads((other / LIVE_FILE).read_text())
    live["steps"].append({"step": "flock-rust-tests", "state": "passed"})
    (other / LIVE_FILE).write_text(json.dumps(live))
    got = judge(h.d, rec)
    if third == "running":
        assert got == Verdict(PENDING) and "verdict" not in rec
    else:
        assert got.state == INFRA and rec["verdict"]["state"] == INFRA


def test_lean_audit_s_failures_are_what_it_prints_under_each_failed_package_but_its_run_s_counts():
    log = ("lean-audit: verity/protocols/interface/world: PASS reused\n" + AUDIT.format(n=1)
           + "  tamper: /w/lean-audit-scratch-1-x/security/Proofs/A.olean changed\n"
           "AUDIT /w/lean-audit-scratch-1-x/security: PASS  12 declarations\n  note: fine\n"
           "AUDIT /w/lean-audit-scratch-1-x/Flock: FAIL\nAUDIT: FAIL (security/Proofs, Flock); reports in /out\n"
           "lean-audit: FAIL: unread: Core grew\n")
    named = {"security/Proofs::build: exit 1", "security/Proofs::error: ../Proofs/A.lean:100:2: Tactic `rfl` failed",
             "security/Proofs::tamper: security/Proofs/A.olean changed", "Flock::rest", "lean-audit: FAIL: unread: Core grew"}
    assert audit_failures(log, "rest") == named == audit_failures(log.replace("scratch-1-x", "scratch-22-y"), "rest")
    assert audit_failures("AUDIT: PASS; reports in /out\n", "rest") == set()


# -- a failure's records, read: copies of real checks' records, cut to what the reader reads

TREE = "/workspace/research/scratch/r-x/tree"
BOUNDARY = "tests/test_boundaries.py::test_circuit_check_imports_no_workspace_distribution_but_verity"
ROOT_SUITE_LOG = f"""=================================== FAILURES ===================================
_______ test_circuit_check_imports_no_workspace_distribution_but_verity ________

    def test_circuit_check_imports_no_workspace_distribution_but_verity() -> None:
        packages = _workspace_packages() - {{"circuit_check"}}
>       assert not offenders, ("circuit-check imports `verity` and itself, and no other distribution of the workspace. "
                               "CIRCUIT_CHECK_IMPORTS only shrinks.\\n" + "\\n".join(offenders))
E       AssertionError: circuit-check imports `verity` and itself, and no other distribution of the workspace. CIRCUIT_CHECK_IMPORTS only shrinks.
E         tools/verity/circuit_check/src/circuit_check/structural_slots.py: verity_flock
E       assert not ['tools/verity/circuit_check/src/circuit_check/structural_slots.py: verity_flock']

tests/test_boundaries.py:796: AssertionError
=============================== warnings summary ===============================
tests/lint/test_lean_bar.py::test_no_new_findings
  {TREE}/tests/lint/test_lean_bar.py:261: Stale: 1 of tests/lint/allowlists/lean_bar.json's entries allow more than the tree holds:
    verity/protocols/proof/spot/verifier/lean/Spot/OneStageZk.lean [module-doc]: 1 allowed, 0 found: delete the entry
    held(scan(), allowed(), SOFT)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
FAILED {BOUNDARY}
============ 1 failed, 306 passed, 20 warnings in 353.31s (0:05:53) ============
"""
REGRESSION = "tests/regression/test_regression.py::test_reproduces[T0-stoch_value-r101]"
VLLM_LOG = f"""=================================== FAILURES ===================================
_____________________ test_reproduces[T0-stoch_value-r101] _____________________
[gw11] linux -- Python 3.12.14 {TREE}/.venv/bin/python
>       assert not problems, (f"#{{row.number}} {{row.key}}: {{check_name}} does not reproduce {{what}}")
E       AssertionError: #101 llama32-1b__bf16__l40s: stoch_value [T0, strong] does not reproduce the expected contract (expected/<row>.json)
E           $.verdict: expected "PASS" != actual "FAIL"

tests/regression/test_regression.py:206: AssertionError
=========================== short test summary info ============================
FAILED {REGRESSION}
"""
#: a suite whose tests' own runs its machine refused, one test's code quoting a full disk it fakes
REFUSED_LOG = """=================================== FAILURES ===================================
___________ test_a_stage_timeout_ends_the_runs_workers_outside_its_group ___________

        def dump(procs, **kw):
            raise OSError(28, "No space left on device")
>       assert trun.main(argv) == 0
E       AssertionError: assert 75 == 0
----------------------------- Captured stderr call -----------------------------
[tele run] refused to start the workload: this machine caps each login session at MemoryMax=80% (/etc/systemd/system/session-.scope.d), but this run's cgroup /user.slice/check.scope has memory.max max, so its workload would run with no limit of its own.
=========================== short test summary info ============================
FAILED tests/test_telemetry.py::test_a_stage_timeout_ends_the_runs_workers_outside_its_group - AssertionError: assert 75 == 0
"""
SCRATCH = "/workspace/research/cache/verity-check/lean-audit-scratch-{n}"
BUILD_LOG = f"""AUDIT {SCRATCH}/Security/Proofs: FAIL; built in the sandbox
  staged: 868 of its 4967 keyed modules from the artifact cache
  build: exit 1
    warning: ../Proofs/Flock/SessionLoop/Concrete/Inputs.lean:86:6: `dif_pos` has been deprecated: Use `dite_eq_left` instead
    ✔ [14248/14263] Built Proofs.Flock.SessionLoop.Concrete.Sizes ({{s}}s)
    ⚠ [14250/14263] Built Proofs.Flock.SessionLoop.Concrete.Inputs ({{s}}s)
    Some required targets logged failures:
    - Proofs.Flock.SpotFlock.ScopeOf
    error: build failed

AUDIT {SCRATCH}/Security/Properties: FAIL; built in the sandbox
  staged: 560 of its 658 keyed modules from the artifact cache
  sampled: 12 of the 560 modules its build didn't compile, recompiled in {{s}}.1 s (0 equal as object graphs): Spot.Docket
  lean: proved_in: ../Proofs's build did not pass (its report says why), so its facts are not read
AUDIT: FAIL ({SCRATCH}/Security/Proofs, {SCRATCH}/Security/Properties); reports in /workspace/research/runs/r-x/lean-audit
"""
TAMPER_LOG = f"""AUDIT {SCRATCH}/verity/protocols/accounting/network/attester/program/lean: FAIL; built in the sandbox
  tamper: {SCRATCH}/verity/core/service/flock/.lake/build/lib/lean/Flock/Canon.olean changed
  build: exit 1
    error: object file verity/core/service/flock/.lake/build/lib/lean/Flock/Canon.olean of module Flock.Canon does not exist
AUDIT: FAIL ({SCRATCH}/verity/protocols/accounting/network/attester/program/lean); reports in /workspace/research/runs/r-x/lean-audit
"""


def _row(name: str, suite: str, *tests: str, **more) -> dict:
    return {"name": name, "suite": suite, "status": "failed", "step": "pytest", "failed_tests": list(tests),
            "beyond_tests": False, **more}


def test_the_repository_s_suite_failing_a_boundary_test_is_read_as_that_test_naming_its_file_and_the_offender():
    """The repository's own suite failed a boundary test, its report naming the file at fault: the failure is that test,
    named by the test's file and the offender, from the report's failures and not its warnings; its reads are unbounded,
    since the suite's directory is the tree, and the failure is its own."""
    got = read_suite("repository", _row("repository", ".", BOUNDARY), ROOT_SUITE_LOG, "rest", None, frozenset(), TREE)
    assert got == Read(frozenset({f"repository::{BOUNDARY}"}), frozenset(
        {"tests/test_boundaries.py", "tools/verity/circuit_check/src/circuit_check/structural_slots.py"}), None, "own")
    assert read_suite("repository", _row("repository", "."), ROOT_SUITE_LOG, "rest", None).tests == {"repository::rest"}


def test_a_suite_s_failing_test_is_read_by_its_id_and_its_file_from_the_repository_s_root():
    """lean-suites failed one parametrized test of the vLLM suite: read as that test, named by its file under the suite's
    directory, the interpreter's path in the venv left out; its reads are what the suite declares."""
    declared = frozenset({"integrations/vllm", "pyproject.toml"})
    got = read_suite("verity-vllm", _row("verity-vllm", "integrations/vllm", REGRESSION, step="lean-suites"), VLLM_LOG, "rest",
                     declared, frozenset({"integrations/vllm"}), TREE)
    assert got == Read(frozenset({f"verity-vllm::{REGRESSION}"}),
                       frozenset({"integrations/vllm/tests/regression/test_regression.py"}), declared, "own")


def test_a_suite_failed_by_its_machine_is_infra_by_what_its_run_printed_not_by_what_a_test_s_code_quotes():
    row = _row("research", "tools/research", "tests/test_telemetry.py::test_a_stage_timeout_ends_the_runs_workers_outside_its_group")
    assert suite_kind(row, REFUSED_LOG) == "infra"
    assert suite_kind(row, REFUSED_LOG.replace("this machine caps", "this machine limits")) == "infra", "as an older run printed it, or now"
    assert suite_kind(row, REFUSED_LOG.replace("[tele run] refused", "[tele run] started")) == "own"
    assert suite_kind({**row, "timed_out": 900.0}, REFUSED_LOG) == "timeout"
    assert suite_kind({**row, "nondeterministic": row["failed_tests"]}, "") == "flaky"


NUMBERED_DIR_LOG = """==================================== ERRORS ====================================
_________________ ERROR at setup of test_random_chains[synth] __________________

tmp_path_factory = TempPathFactory(_given_basetemp=PosixPath('/workspace/tmp/verity-suite-2306m276_5z3t/b'))

    @pytest.fixture(autouse=True)
    def _host_isolated(monkeypatch, tmp_path_factory):
>       _without_host(str(tmp_path_factory.mktemp("host")), env)
E       OSError: could not create numbered dir with prefix host in /workspace/tmp/verity-suite-2306m276_5z3t/b after 10 tries

../../../../tools/verity/check/guard/verity_suite_guard.py:232: OSError
=========================== short test summary info ============================
ERROR tests/test_network_attester_compile_slice_v6.py::test_random_chains[synth]
"""


def test_a_suite_whose_tests_pytest_could_give_no_temporary_directory_is_failed_by_its_machine():
    """A full disk reaches a suite's tests as pytest's own error, which drops the errno: `mktemp` could not create its numbered
    directory under the basetemp after its tries.  That is the machine's (or its shared scratch's) fault, never the change's."""
    row = _row("verity/protocols/accounting/network/verifier", "verity/protocols/accounting/network/verifier",
               "tests/test_network_attester_compile_slice_v6.py::test_random_chains[synth]", step="lean-suites")
    assert suite_kind(row, NUMBERED_DIR_LOG) == "infra"
    assert suite_kind(row, NUMBERED_DIR_LOG.replace("could not create numbered dir", "could not parse its config")) == "own"


CLOSED_POOL_LOG = ("lean_slot: /workspace/research/locks/lean-slots reads `audit 0`: pool 'audit' is closed on this machine, "
                   "so this request takes no slot and joins no line; run it on a machine whose `lean_slot.py --status` lists "
                   "a slot of pool 'audit'\n")


def test_a_lean_step_refused_by_a_pool_its_machine_closed_is_failed_by_its_machine():
    """A Lean step asking for a slot of a pool its machine's slots file sets to 0 exits 1 at once, naming the closed pool:
    the machine's configuration failed it, never the change."""
    assert step_kind({"step": "lean-build", "rc": 1}, CLOSED_POOL_LOG) == "infra"
    assert step_kind({"step": "lean-build", "rc": 1}, CLOSED_POOL_LOG.replace("pool 'audit' is closed", "pool 'audit' is open")) == "own"


def test_a_step_failed_by_its_change_beside_suites_its_machine_failed_is_named_by_the_change_s_suites_alone():
    """lean-suites failed one suite on its own test and another whose tests a full disk errored: the step's failure is its own
    work, every test of both kept, so the base's word on it reads all of them; but only the suite that failed on its own
    names the culprit, so a member whose files a test the disk broke names isn't ejected for it."""
    own = Read(frozenset({"pouw::tests/test_a.py::t"}), frozenset({"tests/benchmarks/pouw/test_a.py"}), frozenset(), "own")
    disk = Read(frozenset({"vllm::tests/test_b.py::t"}), frozenset({"integrations/vllm/tests/test_b.py"}), frozenset(), "infra")
    got = joined([disk, own], "rest")
    assert got.kind == "own" and got.tests == own.tests | disk.tests
    assert got.named == own.named
    assert joined([disk, disk._replace(named=frozenset({"x.py"}))], "rest").named == {"integrations/vllm/tests/test_b.py", "x.py"}


def test_a_lean_build_s_failure_is_read_as_its_failed_modules_alike_in_every_run_and_its_reads_their_imports():
    """lean-audit failed Security/Proofs's build on one module and Security/Properties for reading its facts: read as lake's
    failed module and the audit's lines, the same in every run whatever its scratch tree and timings, named by the module's
    file, and said only of a build's failure (`audit_built`); one whose build outputs another build changed is the store's."""
    one, two = BUILD_LOG.format(n="1-x", s=23), BUILD_LOG.format(n="22-y", s=31)
    got = read_step("lean-audit", {"step": "lean-audit", "rc": 1}, one, "rest")
    assert got.tests == read_step("lean-audit", {"step": "lean-audit", "rc": 1}, two, "rest").tests == {
        "Security/Proofs::build: exit 1", "Security/Proofs::- Proofs.Flock.SpotFlock.ScopeOf",
        "Security/Proofs::error: build failed",
        "Security/Properties::lean: proved_in: ../Proofs's build did not pass (its report says why), so its facts are not read"}
    assert got.named == {"Security/Proofs/Flock/SpotFlock/ScopeOf.lean"} and got.kind == "own" and audit_built(one)
    tamper = read_step("lean-audit", {"step": "lean-audit", "rc": 1}, TAMPER_LOG.format(n="1-x"), "rest")
    assert tamper.kind == "store-state" and tamper.reads is None and not audit_built(TAMPER_LOG.format(n="1-x"))


def test_a_lean_build_reads_its_failed_modules_their_imports_in_the_tree_what_they_include_and_their_packages_lake_files(tmp_path):
    files = {"pkg/lakefile.toml": "", "pkg/lean-toolchain": "", "pkg/data/a.json": "{}",
             "pkg/Pkg/A.lean": 'import Pkg.B\nimport Mathlib.Foo\ndef a := include_str "../data/a.json"\n',
             "pkg/Pkg/B.lean": "public import Pkg.C -- and nothing else\n", "pkg/Pkg/C.lean": "def c := 1\n",
             "pkg/Pkg/D.lean": "import Pkg.A\n", "other/E.lean": "def e := 1\n"}
    for p, text in files.items():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_text(text)
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "x")
    got = lean_reads(tmp_path, "HEAD", ["pkg/Pkg/A.lean"])
    assert {"pkg/Pkg/A.lean", "pkg/Pkg/B.lean", "pkg/Pkg/C.lean", "pkg/data/a.json", "pkg/lakefile.toml",
            "pkg/lean-toolchain", "tools/verity/lean"} <= got
    assert "pkg/Pkg/D.lean" not in got and "other/E.lean" not in got
    assert lean_reads(tmp_path, "HEAD", ["pkg/Pkg/Z.lean"]) is None and lean_reads(tmp_path, "HEAD", []) is None


def test_a_suite_s_reads_are_narrowed_by_what_its_run_traced_unless_a_program_no_tracer_sees_into_ran():
    """`traced_reads`: the declared paths but their directories, with what the run traced and what its tests read of each
    other; the declared paths whole where the failing module, or a session fixture, ran an untraced program; and either with
    each path read outside the declared ones."""
    declared, dirs = frozenset({"pkg", "shared", "pyproject.toml"}), frozenset({"pkg", "shared"})
    report = {"traced": ["F\tpkg/a.py", "L\tshared/data", "F\tpkg/tests/test_a.py"], "untraced": {},
              "reads": {"pkg/tests/test_a.py": ["pkg/tests/helpers.py"]}, "outside": {}}
    trace = "F\tpkg/tests/test_a.py\tpkg/b.py\nO\tpkg/tests/test_a.py\tdocs/x.md\n"
    got = traced_reads(declared, dirs, "pkg", {"pkg/tests/test_a.py"}, report, trace)
    assert {"pkg/a.py", "pkg/b.py", "shared/data", "pkg/tests/helpers.py", "docs/x.md", "pyproject.toml"} <= got
    assert not meets(("pkg/c.py",), got) and not meets(("shared/y.py",), got)
    for blind in ({"untraced": {"pkg/tests/test_a.py": ["git"]}}, {"untraced": {"*": ["git"]}}, {"traced": None}):
        assert traced_reads(declared, dirs, "pkg", {"pkg/tests/test_a.py"}, {**report, **blind}, trace) == declared | {"docs/x.md"}
    assert traced_reads(declared, dirs, "pkg", {"pkg/tests/test_a.py"}, report, "X\tpkg/tests/test_a.py\t/usr/bin/git\n") == declared
    assert traced_reads(None, dirs, "pkg", {"pkg/tests/test_a.py"}, report, trace) is None


def test_a_suites_guard_report_that_was_never_fetched_or_was_cut_short_reads_as_none(tmp_path):
    """A failed suite's guard report and children's reads beside its log: absent (a suite with none, or a fetch that brought
    none) reads as no report and no reads, which leave its declared inputs whole; so does a report that is empty, cut short
    or not a JSON object, the one a pytest that died in its session finish leaves, as `suites.read_report` reads it."""
    report, trace = tmp_path / "pkg.json", tmp_path / "pkg.reads"
    assert _json(report) is None and _text(trace) == ""
    report.write_text('{"traced": []}')
    trace.write_text("F\tpkg/tests/test_a.py\tpkg/a.py\n")
    assert _json(report) == {"traced": []} and _text(trace) == "F\tpkg/tests/test_a.py\tpkg/a.py\n"
    for bad in ("", '{"traced": [', "[]"):
        report.write_text(bad)
        assert _json(report) is None


@pytest.mark.parametrize("more", ["", RECORD])
def test_a_lean_audit_failure_is_inherited_only_while_it_prints_no_more_than_the_base_s(world, monkeypatch, tmp_path, more):
    """The base's check and the candidate's fail lean-audit on the same error of the same package, each in its own scratch
    tree: inherited by what the audit printed.  One more failure under the package is the candidate's own."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec_base = start(h.d, base, base, shards=1)
    _slim(h, tmp_path, lean_audit=AUDIT.format(n=1))
    assert judge(h.d, rec_base).state == FAIL
    rec = start(h.d, sha, base, shards=1)
    _slim(h, tmp_path, lean_audit=AUDIT.format(n=2) + more)
    (f,) = based(judge(h.d, rec), rec_base).failed
    assert f.key != f.base_key and f.inputs == {"security/Proofs/A.lean"} and _inherited(f) is (not more)
    assert f.tests - f.base_tests == ({"security/Proofs::record: the statement of G changed"} if more else set())
    assert unnamed(f.key) not in f.tests


@pytest.mark.parametrize("kind, inherited", [("infra", False), ("timeout", False), ("own", True)])
def test_a_base_whose_machine_failed_a_step_says_nothing_of_the_tests_its_candidate_fails_there(kind, inherited):
    """The run beside `main` failed pytest where its disk filled, erroring every test that wanted a temporary directory; a
    candidate on `main` fails one of those tests on a sound machine.  The base's word on that test is unknown, not a failure,
    so the candidate's failure is its own and it doesn't land; a base that failed the test on its own work still answers."""
    tests = ["prove_path::tests/test_a.py::t", "prove_path::tests/test_b.py::t"]
    base = {"verdict": {"state": FAIL, "failed": [{"task": "step pytest", "key": "kb", "inputs": [], "tests": tests,
                                                   "kind": kind}]}}
    v = Verdict(FAIL, (Failed("step pytest", "kc", frozenset(), "kb0", frozenset(tests[:1]), kind="own"),), ended=True)
    (f,) = (got := based(v, base)).failed
    assert f.base_tests == (frozenset(tests) if inherited else None)
    assert _inherited(f) is inherited and _reading(got) == (PASS if inherited else FAIL)


# -- lean-audit taken from the base's check

#: the steps a check taking lean-audit from its base's is sent
FREE = ",".join(s for s in AFTER_LANDING if s != "lean-audit")


@pytest.mark.parametrize("shards", [1, 3, "auto:2"])
def test_a_check_taking_lean_audit_from_its_base_s_runs_every_step_but_it_and_its_record_says_whose(world, monkeypatch,
                                                                                                    tmp_path, shards):
    """``audit_from``, the candidate the check is built on: every step of `AFTER_LANDING` but lean-audit is sent, to each
    shard alike and to an auto plan's making, and the record says whose verdict on lean-audit it takes (``lean_audit_from``).
    Judged on no lean-audit, it lends none to a check above it (`audits`), where the check of its base, which ran it, does.
    The run beside a graph2 check runs no lean-audit, so it takes none."""
    h, base, sha, _ = _harness(world, monkeypatch)
    h.d.on, plans = "m1,m2,m3", Plans(h.d, tmp_path)
    rec_base = start(h.d, base, base, shards=1)
    rec = start(h.d, sha, base, shards=shards, audit_from=base)
    if shards == "auto:2":
        assert plans.asked == [(sha, FREE, None, 2)] and rec["plan"]["deferred"] == FREE and len(h.posted) == 1
    else:
        assert [steps for _, steps, _ in h.posted[1:]] == [FREE] * shards
    assert (rec["lean_audit_from"], rec["gate"], "lean-audit" in rec["steps"]) == (base, CHECK, False)
    assert any(f"as candidate {sha[:12]}'s check, lean-audit {base[:12]}'s: " in x for x in world.logs), world.logs
    assert audits(h.d, rec_base) and not audits(h.d, rec) and not audits(h.d, None)
    with pytest.raises(ValueError, match="only the check that gates"):
        start(h.d, sha, base, audit_from=base)


@pytest.mark.parametrize("says", ["passed", "failed", "running", "no record"])
def test_a_check_that_took_lean_audit_from_its_base_s_passes_it_exactly_when_that_check_passed_it(world, monkeypatch,
                                                                                                   tmp_path, says):
    """The candidate's own check passed every step it ran, and its base, whose check ran lean-audit, has landed: its verdict
    on lean-audit is the one the run beside `main` keeps, here its base's run beside itself.  Where that run passed it, a
    pass; where it failed it, `main` red on lean-audit, a fail on that very failure, ended, which `based` reads as the
    base's; either kept in the candidate's record as if it had run the step, so it answers for it once its candidate is
    `main`, and read from there.  While that run runs, or with none given, as while its base is in flight, a pass is pending
    and a fail not ended, the record unchanged: the candidate never passes on its other steps alone."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec_base = start(h.d, base, base, shards=1)
    if says in ("passed", "failed"):
        _slim(h, tmp_path, **({"lean_audit": AUDIT.format(n=1)} if says == "failed" else {}))
        assert judge(h.d, rec_base).state == (FAIL if says == "failed" else PASS)
    rec = start(h.d, sha, base, shards=1, audit_from=base)
    _slim(h, tmp_path)
    own = judge(h.d, rec)
    assert own == Verdict(PASS) and "lean-audit" not in rec["verdict"]["passed"]
    was, below = json.loads(json.dumps(rec)), None if says == "no record" else rec_base
    got = audited(h.d, own, rec, below)
    if says == "passed":
        assert got == own and rec["verdict"]["passed"] == [*was["verdict"]["passed"], "lean-audit"]
    elif says == "failed":
        (f,) = based(got, rec_base).failed
        assert (got.state, got.ended, f.task, _inherited(f)) == (FAIL, True, "step lean-audit", True)
        assert rec["verdict"]["state"] == FAIL and rec["verdict"]["failed"] == rec_base["verdict"]["failed"]
    else:
        assert got == Verdict(PENDING) and rec == was
        red = Verdict(FAIL, (_failed(h, base, sha, "pytest"),), ended=True)
        assert audited(h.d, red, rec, below) == replace(red, ended=False)
    if says in ("passed", "failed"):
        assert judge(h.d, rec) == got == audited(h.d, judge(h.d, rec), rec, None), "kept, it is read from the record"


def test_where_lean_audit_gates_nothing_no_check_lends_it_and_none_waits_on_its_base_s(world, monkeypatch, tmp_path):
    """drive.toml's warn step gates nothing: a check that ran it lends no verdict on it, and one that took it from its base's
    check doesn't wait on that check's."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec_base = start(h.d, base, base, shards=1)
    rec = start(h.d, sha, base, shards=1, audit_from=base)
    _slim(h, tmp_path)
    own = judge(h.d, rec)
    assert audits(h.d, rec_base) and audited(h.d, own, rec, rec_base) == Verdict(PENDING)
    h.d.warn_steps = ("lean-audit",)
    assert not audits(h.d, rec_base) and audited(h.d, own, rec, rec_base) == own == Verdict(PASS)


def _lean(files, paths):
    """Those of ``paths`` that are Lean inputs of the tree holding ``files``."""
    inputs = lean_inputs(files)
    return [p for p in paths if meets((p,), inputs)]


def test_of_check_s_own_code_a_lean_input_is_common_py_and_the_code_that_runs_the_lean_audit_step():
    """Of `tools/check`: `common.py`, which every audit's key holds (the auditor imports it: `lean_audit.tool_files`),
    and the code that runs the lean-audit step, which no key holds (`LEAN_AUDIT_STEP`): `check.py` and the wrapper it runs
    an audit in.  A change to check.py alone is a Lean input, so its candidate audits itself: on the verdict of the candidate
    below, a step it broke would land unrun and fail in the next candidate that audits.  What every candidate's check runs
    is none: `slot.py`, check's settings, its policy, or a test of any of them."""
    check = "tools/check"
    lean = [f"{check}/check.py", f"{check}/common.py", f"{check}/lean_slot.py"]
    other = [f"{check}/slot.py", f"{check}/settings.py", f"{check}/policy.toml", f"{check}/drive.toml",
             f"{check}/tests/test_slot.py", f"{check}/tests/test_check.py", f"{check}/tests/test_verdicts.py"]
    assert tuple(lean[::2]) == LEAN_AUDIT_STEP
    assert _lean([*lean, *other], [*lean, *other]) == lean
    assert _lean([*lean, *other], [f"{check}/check.py"]) == [f"{check}/check.py"]
    assert _lean([*lean, *other], [f"{check}/slot.py", f"{check}/settings.py"]) == []
    assert set(lean) <= set(lean_inputs(other)), "each is one in a tree that doesn't hold it yet"


def test_of_the_lean_check_s_code_a_lean_input_is_what_a_key_holds_and_the_ratchet_with_its_limits():
    """Of `tools/verity/lean`: the files every audit's key holds (`lean_audit.tool_files`), with the task graph's contract;
    `lean_changed.py`, which every records key holds beside them; and what no key holds but lean-audit's verdict or a lock run's
    commit does: the unread ratchet and the two files a lock run repairs (`merge.REPAIRED`: the ratchet's limits and those of
    `tests/test_lean_packages.py`).  Not its tests and their fixtures, a Lake file among them, its docs, nor the tools beside
    the audit that no key holds."""
    tool = "tools/verity/lean"
    lean = [f"{tool}/check.py", f"{tool}/lean_audit.py", f"{tool}/lean_changed.py", f"{tool}/module_keys.py",
            f"{tool}/unread.py", "tools/verity/graph/verity_graph/contract.py", *sorted(REPAIRED)]
    other = [f"{tool}/README.md", f"{tool}/merge.py", f"{tool}/warm.py", f"{tool}/unread_gate.py",
             f"{tool}/tests/test_cache.py", f"{tool}/tests/fixtures/control/lakefile.toml",
             f"{tool}/tests/fixtures/control/lake-manifest.json", f"{tool}/tests/fixtures/control/data.json",
             "tools/verity/graph/verity_graph/keys.py", "tests/test_repository.py", "tools/verity/lean-tools/x.py"]
    assert _lean([*lean, *other], [*lean, *other]) == lean


def test_a_lean_package_s_lean_file_and_its_lock_are_lean_inputs_and_its_prose_and_pytest_files_are_not():
    """A Lean package is a directory holding a lakefile or a lock, wherever the tree puts it, and a Lean input is each file
    of it an audit reads (`lean_audit.own_files`): a Lean file, the lock, the Lake files, a file a module reads with
    `include_str`, as pouw's `check/models.json`, a script, the vectors its tests read, and those of a package nested in it.
    Its README, its pytest files and their settings and its .gitignore, which no audit reads, are not, nor a file beside or
    above the package or in a directory named like it."""
    pouw, rand, pous = ("verity/protocols/accounting/compute/pouw/verifier/lean/check", "verity/commitments/randomness",
                        "tools/pous_grader")
    lean = [f"{pouw}/lakefile.toml", f"{pouw}/lake-manifest.json", f"{pouw}/lean-toolchain", f"{pouw}/PouwVerifier/Credit.lean",
            f"{pouw}/models.json", f"{pouw}/tests/pouw_check_cases.py", f"{pouw}/inner/lakefile.toml", f"{pouw}/inner/data.json",
            f"{rand}/lakefile.lean", f"{rand}/__init__.py", f"{rand}/tests/vectors.json",
            f"{pous}/lean-audit.json", f"{pous}/Grader.lean", f"{pous}/check.sh", f"{pous}/TRUSTED.sha256"]
    other = [f"{pouw}/README.md", f"{pouw}/tests/test_pouw_check.py", f"{pouw}/tests/conftest.py", f"{pouw}/pyproject.toml",
             f"{pouw}/.gitignore", f"{pouw}/inner/README.md", f"{rand}/tests/test_vectors.py", f"{pous}/DESIGN.md",
             "verity/protocols/README.md", "verity/protocols/accounting/compute/pouw/models.json", "verity/commitments/randomness2/x.py",
             "verity/protocols/accounting/memory/pous/leaner/x.json", "a.txt"]
    assert _lean([*lean, *other], [*lean, *other]) == lean
    assert meets(("a.txt",), lean_inputs(["lakefile.toml", "a.txt"])) and not meets(("a.txt",), lean_inputs(["a.txt"]))


def test_a_lean_source_is_a_lean_input_wherever_it_is_and_any_other_file_only_in_a_lean_package():
    """A Lean file counts in a package or outside every one.  A README, a Lake manifest or a toolchain file outside every
    package, under security/ as anywhere, is in no key and doesn't; a path that only starts like a Lean input doesn't, nor
    the environment's files, which every step reads."""
    lean = ["Main.lean", "security/Definitions/Core.lean", "benchmarks/verifier_cost/whole_run/Main.lean",
            "tests/tools/verity/lean/fixtures/control/Control.lean"]
    other = ["security/README.md", "security/Proofs/notes.txt", "lean-toolchain", "verity/x/lake-manifest.json",
             "docs/security.md", "tools/verity/checkers/x.py", "verity/ml/circuits/ops.py", "uv.lock", ".python-version",
             "lean.md"]
    assert _lean([*lean, *other], [*lean, *other]) == lean


def test_a_path_a_change_deletes_is_a_lean_input_of_the_tree_listed_with_it():
    """The audit's declaration says of a path what it says of a file there, and the tree a change leaves no longer lists a
    file it deletes: a package's deleted file is a Lean input of that tree listed with the path, as a change is judged, and
    a deleted README of it still isn't."""
    pkg = "verity/protocols/accounting/compute/pouw/verifier/lean/check"
    left = [f"{pkg}/lakefile.toml", f"{pkg}/PouwVerifier/Credit.lean"]
    gone = [f"{pkg}/models.json", f"{pkg}/README.md"]
    assert _lean(left, gone) == [] and _lean([*left, *gone], gone) == [f"{pkg}/models.json"]


def test_the_lean_inputs_are_read_through_the_loop_s_own_copy_of_the_audit_s_declaration(monkeypatch, tmp_path):
    """`lean_inputs` holds no list of its own: it calls the `own_files` and `tool_files` of the `lean_audit.py` in the tree
    the loop runs from, the functions every audit's key and every records key is built from, so a file that module stops or
    starts reading leaves or joins the loop's Lean inputs with it.  A copy that can't be loaded is an error the caller is
    told (the loop then audits), never an empty list."""
    from research import vqueue_slim
    from research.queue import QueueError

    assert vqueue_slim.OWN_AUDIT == Path(__file__).resolve().parents[3] / "tools" / "verity" / "lean" / "lean_audit.py"
    files = ["pkg/lakefile.toml", "pkg/A.json", "pkg/README.md", "tools/verity/lean/check.py", "tools/verity/lean/warm.py"]
    audit = vqueue_slim._declaration()
    assert _lean(files, files) == ["pkg/lakefile.toml", "pkg/A.json", "tools/verity/lean/check.py"]
    monkeypatch.setattr(audit, "UNREAD_NAMES", {"*.json": "read by nothing"})
    monkeypatch.setattr(audit, "NOT_READ", {"check.py": "read by nothing"})
    assert _lean(files, files) == ["pkg/lakefile.toml", "pkg/README.md", "tools/verity/lean/warm.py"]
    monkeypatch.setattr(vqueue_slim, "OWN_AUDIT", tmp_path / "lean_audit.py")
    monkeypatch.setattr(vqueue_slim, "_declaration", vqueue_slim._declaration.__wrapped__)
    with pytest.raises(QueueError, match="the audit's declaration of what it reads .* can't be loaded: FileNotFoundError"):
        lean_inputs(files)


def test_failures_are_what_an_ended_run_failed_of_a_step_by_what_its_log_names_once_its_verdict_is_kept(
        world, monkeypatch, tmp_path):
    """`failures` reads a step `judge` leaves out (circuit-check, ratchet-gate), once the run's verdict is kept: each failure
    its log names, the step itself where it names none, none where it passed; None while the run runs, of a record with no
    run, and where the step didn't run to its end (skipped, stopped, killed, or absent from every shard)."""
    h, base, sha, _ = _harness(world, monkeypatch)
    rec = start(h.d, sha, base, shards=1)
    assert failures(h.d, rec, "circuit-check") is None and failures(h.d, None, "circuit-check") is None
    d = _slim(h, tmp_path, circuit_check="FAIL lowering/dead Callee_v1\n", ratchet_gate="  #4 (000000000004): failed: grows\n",
              lean_build="error: it failed\n")
    assert failures(h.d, rec, "circuit-check") is None                    # its verdict isn't kept yet
    assert judge(h.d, rec).state == FAIL
    assert failures(h.d, rec, "circuit-check") == {"lowering/dead Callee_v1": "lowering/dead Callee_v1"}
    assert failures(h.d, rec, "ratchet-gate") == {"#4": "#4 (000000000004): grows"}
    assert failures(h.d, rec, "lean-build") == {"lean-build": "lean-build failed, its log naming no failure"}
    assert failures(h.d, rec, "pytest") == {} and failures(h.d, {**rec, "ids": []}, "pytest") is None
    for how in ({"rc": 137}, {"rc": -9}, {"rc": SIGTERM_RC}, {"status": "skipped"}, {"status": "stopped"}, None):
        _rewrite(d, circuit_check=how)
        assert failures(h.d, rec, "circuit-check") is None, how
    assert failures(h.d, rec, "ratchet-gate") == {"#4": "#4 (000000000004): grows"}


def test_failures_of_a_sharded_run_are_those_of_each_shard_that_failed_the_step_which_a_twin_s_pass_answers_for(
        world, monkeypatch, tmp_path):
    """Of the check that gates, a step is failed in a shard where no twin passed it, and what it failed is what each twin
    that failed it to its end names (not one that skipped it, or that a SIGTERM stopped); with no live record a shard's steps
    are those its steps.jsonl names, every shard having ended."""
    h, base, sha, _ = _harness(world, monkeypatch)
    twins = {"r-1": ({"status": "failed", "rc": 1}, "A_v1"), "r-1b": ({"status": "passed"}, None),
             "r-2": ({"status": "failed", "rc": 1}, "B_v1"), "r-2b": ({"status": "skipped"}, None),
             "r-2c": ({"status": "failed", "rc": SIGTERM_RC}, "C_v1")}
    h.evidence = []
    for rid, (st, target) in twins.items():
        (d := tmp_path / rid).mkdir()
        (d / "steps.jsonl").write_text(json.dumps({"step": "circuit-check", **st, "log": "circuit-check.log"}) + "\n")
        (d / "circuit-check.log").write_text(f"FAIL lowering/dead {target}\n" if target else "")
        h.evidence.append(d)
    rec = {"ids": list(twins), "groups": [["r-1", "r-1b"], ["r-2", "r-2b", "r-2c"]], "tip": sha, "base": base, "gate": CHECK,
           "verdict": {"state": PASS}}
    assert failures(h.d, rec, "circuit-check") == {"lowering/dead B_v1": "lowering/dead B_v1"}
    rec = {**rec, "groups": [["r-1"], ["r-2", "r-2b", "r-2c"]]}
    assert failures(h.d, rec, "circuit-check") == {"lowering/dead A_v1": "lowering/dead A_v1",
                                                   "lowering/dead B_v1": "lowering/dead B_v1"}


# -- content keys


@pytest.mark.parametrize("step", sorted(BOUNDED))
def test_a_steps_key_changes_with_each_file_it_reads_and_with_no_other(world, step):
    """Each bounded step's reads, as `BUILD`, the replica map and `uv lock --check` declare them at the commit keyed: a change
    to any of them changes the key, a change elsewhere keeps it."""
    _move_main(world, KEYED)
    base = _main(world)
    assert isinstance(reads(world.origin, base, step), frozenset)
    touched, untouched = BOUNDED[step]
    for f in (*touched, *untouched):
        assert (key(world.origin, world.change({f: "changed\n"}), step) != key(world.origin, base, step)) is (f in touched), f


def _decided(sha: str, base: str, files: set[str], v: Verdict) -> list:
    """`vqueue.decide`'s actions on candidate ``sha`` of one member, #1 touching ``files``, on ``base``, `main`, its verdict
    ``v`` as the loop reads it once both checks ended (`Verdict.ended`, which the loop carries past `combine`), its failures
    rerun afresh once already (`vqueue.Rerun`), so a failure of its own is blamed on it."""
    return decide(Snapshot(base, (Ready(1, "h1", frozenset(files)),),
                           (Candidate(sha, base, (1,), ("h1",), replace(v, ended=True), reruns=1),)))


def test_a_failed_step_its_base_reads_unchanged_is_inherited_so_decide_blames_no_member(world, monkeypatch, tmp_path):
    """The member touches nothing preflight-lock reads: its key at the candidate is its key at the base, which therefore fails it
    too, and `decide` takes the failure as inherited: no member is suspected or ejected, and the candidate advances under top's
    rule (a candidate whose every failure is inherited advances), its base ringing red before it."""
    h, base, sha, _ = _harness(world, monkeypatch, tree=KEYED, change={"docs/notes.md": "more\n"})
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, preflight_lock="error: the lock needs to be updated, but `--check` was provided\n")
    v = judge(h.d, rec)
    (f,) = v.failed
    assert f == _failed(h, base, sha, "preflight-lock", f.inputs) and f.key == f.base_key
    acts = _decided(sha, base, {"docs/notes.md"}, v)
    (drop,) = [a for a in acts if isinstance(a, Drop) and a.sha == sha]
    assert drop.outcome.inherited == (f,) and drop.outcome.suspects == ()
    assert not [a for a in acts if isinstance(a, Eject)]
    assert Advance(sha) in acts or [a.failed for a in acts if isinstance(a, Red)] == [(f,)]


@pytest.mark.parametrize("touched", BOUNDED["preflight-lock"][0])
def test_a_member_touching_what_the_failed_step_reads_owns_the_failure(world, monkeypatch, tmp_path, touched):
    h, base, sha, _ = _harness(world, monkeypatch, tree=KEYED, change={touched: "changed\n"})
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, preflight_lock="error: the lock needs to be updated, but `--check` was provided\n")
    (f,) = (v := judge(h.d, rec)).failed
    assert f.key != f.base_key is not None
    (drop,) = [a for a in _decided(sha, base, {touched}, v) if isinstance(a, Drop) and a.sha == sha]
    assert drop.outcome.inherited == () and drop.outcome.suspects == (1,)


@pytest.mark.parametrize("step", ["preflight-lints", "ratchet-gate"])
def test_a_step_read_whole_is_keyed_on_the_tree_so_its_failure_is_never_inherited_by_its_key(world, monkeypatch, tmp_path, step):
    """preflight-lints' lints read every file, and ratchet-gate judges the merges above the base: a change to a file no
    bounded step reads still changes their key, and the member is suspected."""
    h, base, sha, _ = _harness(world, monkeypatch, off_gate=("circuit-check",), tree=KEYED, change={"docs/notes.md": "more\n"})
    assert reads(h.q.workdir, sha, step) == WHOLE[step]
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, **{step.replace("-", "_"): "failed\n"})
    (f,) = (v := judge(h.d, rec)).failed
    assert f == _failed(h, base, sha, step, f.inputs) and f.key != f.base_key is not None
    (drop,) = [a for a in _decided(sha, base, {"docs/notes.md"}, v) if isinstance(a, Drop) and a.sha == sha]
    assert drop.outcome.inherited == () and drop.outcome.suspects == (1,)


@pytest.mark.parametrize("below", ["failed", "passed", "running", "killed"])
def test_a_step_read_whole_is_inherited_only_when_the_run_beside_the_base_s_check_failed_it_too(world, monkeypatch, tmp_path,
                                                                                                below):
    """Never at its base's key, a failure of a step read whole is compared by its test (`step_test`) with the run beside the
    base's own check (`based`): failed there too, it is inherited, and `decide` blames no member; passed there, it is the
    member's; while that run runs, or once it ended in infra, it is unknown, so the member is suspected as before."""
    h, base, sha, _ = _harness(world, monkeypatch, tree=KEYED, change={"docs/notes.md": "more\n"})
    rec_base = start(h.d, base, base)
    if below == "killed":
        _rewrite(_slim(h, tmp_path, preflight_fixtures="Killed\n"), preflight_fixtures={"rc": 137})
    elif below != "running":
        _slim(h, tmp_path, **({"preflight_lints": LINT_LOG} if below == "failed" else {}))
    assert judge(h.d, rec_base).state == {"failed": FAIL, "passed": PASS, "running": PENDING, "killed": INFRA}[below]
    rec = start(h.d, sha, base)
    _slim(h, tmp_path, preflight_lints=LINT_LOG)
    assert based(judge(h.d, rec), None) == judge(h.d, rec)
    (f,) = (v := based(judge(h.d, rec), rec_base)).failed
    assert f.tests == {"step:preflight-lints"} and f.key != f.base_key is not None
    assert f.base_tests == {"failed": {"step:preflight-lints"}, "passed": frozenset(), "running": None, "killed": None}[below]
    (drop,) = [a for a in _decided(sha, base, {"docs/notes.md"}, v) if isinstance(a, Drop) and a.sha == sha]
    assert (drop.outcome.inherited, drop.outcome.suspects) == (((f,), ()) if below == "failed" else ((), (1,)))

@pytest.mark.parametrize("build", [None, BUILD_SRC.replace("CHECK_READS = (", "CHECK_READS = tuple(sorted(") + "))\n",
                                   BUILD_SRC.replace('"settings.py"', "SETTINGS"), "VERIFIER = (\n"])
def test_a_tree_not_declaring_lean_agreements_reads_as_plain_data_keys_every_step_on_the_whole_tree(world, build):
    """Without `BUILD`'s declarations as plain data (none, a call, a name, a syntax error), what lean-agreement and check read
    can't be bounded: each step is keyed on the whole tree, and nothing in the declaration is run."""
    _move_main(world, {k: v for k, v in KEYED.items() if k != BUILD} | ({BUILD: build} if build else {}))
    base = _main(world)
    sha = world.change({"docs/notes.md": "more\n"})
    for step in BOUNDED:
        assert BUILD in reads(world.origin, base, step)
        assert key(world.origin, sha, step) != key(world.origin, base, step)


def test_a_key_is_none_for_a_commit_git_cant_read(world):
    assert key(world.origin, "0" * 40, "preflight-lock") is None is key(world.origin, "0" * 40, "preflight-lints")


# -- combine

#: combine's table: graph2's verdict -> the candidate's, for each of the run's in `COLUMNS`
COLUMNS = (PENDING, PASS, FAIL, INFRA)
TABLE = {PENDING: (PENDING, PENDING, FAIL, INFRA),
         PASS: (PENDING, PASS, FAIL, INFRA),
         FAIL: (FAIL, FAIL, FAIL, FAIL),
         INFRA: (INFRA, INFRA, FAIL, INFRA),
         LIST_FAILED: (PENDING, LIST_FAILED, FAIL, INFRA)}


def _verdict(state: str, who: str) -> Verdict:
    """A verdict of ``state``, with a failure and an infra error named for ``who`` where it has them (a fail can hold both)."""
    failed = (Failed(f"{who} task", f"{who} key", frozenset({who})),) if state == FAIL else ()
    infra = (Failed(f"{who} infra", f"{who} infra key", frozenset()),) if state in (FAIL, INFRA) else ()
    return Verdict(state, failed, infra)


@pytest.mark.parametrize("graph", STATES)
@pytest.mark.parametrize("slim", COLUMNS)
def test_combine_takes_the_candidates_state_from_its_table_with_both_verdicts_failures(graph, slim):
    g, s = _verdict(graph, "graph"), _verdict(slim, "slim")
    assert combine(g, s) == Verdict(TABLE[graph][COLUMNS.index(slim)], g.failed + s.failed, g.infra + s.infra)


def test_combine_refuses_a_state_it_has_no_rule_for():
    with pytest.raises(ValueError, match="no verdict has state 'passed'"):
        combine(Verdict(PASS), Verdict("passed"))


def test_a_suite_may_read_the_tests_of_each_path_it_reads_where_they_mirror_the_tree(world):
    """`suite_reads` is what `suites.inputs_of` lets the suite's guard allow: its directory, its declared inputs and what the
    members it depends on ship, each with its tests at `tests/X` where the commit has them (`suite_layout.mirrors`)."""
    sha = world.change(MIRRORED)
    reads, dirs = suite_reads(world.dev, sha, "tests/adapters/vllm/tests")
    own = {"tests/adapters/vllm/tests", "hardware", "tools/config/x.py", "adapters/vllm", "tools/research"}
    assert reads == frozenset(own | {"tests/hardware", "tests/adapters/vllm", "tests/tools/research", "pyproject.toml",
                                     *SUITE_RUNNER, *ENV})
    assert {"tests/hardware", "tests/adapters/vllm", "tests/tools/research", "hardware"} <= dirs
    assert "tools/config/x.py" not in dirs and "tests/tools/config/x.py" not in reads
    assert suite_reads(world.dev, sha, "tests/verity")[0] == frozenset({"tests/verity", "pyproject.toml", *SUITE_RUNNER, *ENV})
    assert suite_reads(world.dev, sha, ".") == (None, frozenset())
