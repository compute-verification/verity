"""`research.vqueue_records`: the records run of a verified-queue candidate with a member that changes Lean, a lock or a spec,
before its check, launched as a lock run (`Landing.launch_locks`) and judged as one (`lock_outcome`, `resend_locks`), and the
records commit of what it regenerated, a lock commit (`lock_message`) vouched for by the merge gate
(`merge.regenerated_parent`), on `test_landing`'s fakes: `Harness`'s launches, run states, evidence and clock, and
`_live_run`'s run dir, whose Lean report holds each package's report as lean_audit.py writes it."""
from __future__ import annotations

import json
import os
import re
import subprocess

import pytest

from research import merge
from research.landing import CI, LAUNCH_LOST_S, LEAN_STEP, LOST_AFTER_S, NOT_STARTED
from research.queue import IDENTITY, QueueError, Rules
from research.vqueue import FAIL, INFRA, PASS, PENDING, RecordsRun
from research.vqueue_records import LOCK_SUBJECT, commit, judge, lock_message, same_inputs, start
from research.vqueue_slim import lean_key
from test_landing import Harness, _live_run, _steps_run
from test_queue import AUTHORED, NAMED, OWN, World, _git, _who

#: the candidate's lock: two guarantees and a named assumption, each with its owner, and a guarantee with none
LOCKED = {"guarantees": {"T": {"owner": "@proofs"}, "U": {"owner": "@memory-accounting"}, "V": {}},
          "assumptions": {"H": {"owner": "@lean"}}, "reads": {}}
#: a candidate changing `pkg`'s Lean and its lock
CHANGE = {"pkg/A.lean": "theorem a : True := trivial\n", "pkg/lean-audit.json": json.dumps(LOCKED)}
#: what the records run regenerated of `pkg`'s lock
REGENERATED = json.dumps({**LOCKED, "reads": {"M": "2"}}) + "\n"


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def _harness(world: World, monkeypatch, files: dict | None = None) -> tuple[Harness, str]:
    """`Harness`, and candidate ``sha`` (``files``, else `CHANGE`, one commit above `main`) in the queue's clone."""
    h = Harness(world, monkeypatch)
    h.q._clone()
    sha = world.change(files or CHANGE)
    _git(h.q.workdir, "fetch", "-q", "origin", f"refs/dev/{sha}")
    return h, sha


def _report(d, rid: str, packages: dict[str, dict], **extra) -> None:
    """Run dir ``d``'s Lean report (`_live_run`'s) with a report of each package of ``packages`` as lean_audit.py writes one,
    settled on its regenerated record, with the review and `statement_changes` given (default none), and ``extra``."""
    doc = json.loads((d / merge.AUDIT).read_text())
    doc["packages"] = [{"package": pkg, "failures": [], "settled": True, "review": [], "statement_changes": False,
                        **({"regenerated": doc["regenerated"][pkg]} if pkg in doc["regenerated"] else {}), **rep}
                       for pkg, rep in packages.items()]
    (d / merge.AUDIT).write_text(json.dumps(doc | extra))


def _passes(h: Harness, rid: str, sha: str, records: dict[str, str | None] | None = None,
            reports: dict[str, dict] | None = None, **extra):
    """Records run ``rid`` of ``sha`` passed, having regenerated ``records`` ({package: its lock's text}, default `pkg`'s
    `REGENERATED`), each package's report ``reports``'s: its run dir."""
    records = {"pkg": REGENERATED} if records is None else records
    h.run_state[rid] = ("done", 0, None)
    h.evidence = [_steps_run(h.world.tmp, rid, {LEAN_STEP: "passed"})]
    d, h.d.fetch, _ = _live_run(h.world.tmp, rid, sha, records)
    _report(d, rid, {pkg: (reports or {}).get(pkg, {}) for pkg in {*records, *(reports or {})}}, **extra)
    return d


def _vouched(h: Harness, made: str, rid: str) -> str | None:
    return merge.regenerated_parent(h.q.workdir, made, h.q.store, tool="check", kinds=merge.produced(h.q.workdir, "check"),
                                    command=merge.declared_command(h.q.workdir, "check"), deferred=rid, fetch=h.d.fetch)


# -- start


def test_start_launches_a_lock_run_on_the_candidate_on_the_queues_machines_and_keeps_its_record(world, monkeypatch):
    """The records run is a lock run (`launch_locks`: train.sh's `--deferred lean-audit` at the after-landing rank), on the
    candidate's own tree and the queue's machines; its record is a launch's (`_started`) with the candidate and when it
    launched."""
    h, sha = _harness(world, monkeypatch)
    asked, launch = [], h.d.launch_locks
    h.d.launch_locks = lambda repo, tip, machines: asked.append((repo, tip, machines)) or launch(repo, tip, machines)
    rec = start(h.d, sha)
    (rid,) = h.run_state
    assert asked == [(h.q.workdir, sha, "m1")] and h.launched == [(sha, "m1", False)]
    assert rec == {"ids": [rid], "tip": sha, "at": h.clock}
    assert any(x == f"research queue vqueue: train.sh {sha[:12]} m1 --deferred {LEAN_STEP}, the records run of candidate "
                    f"{sha[:12]}: {rid}" for x in world.logs), world.logs


def test_start_launches_nothing_in_a_dry_run_and_none_without_the_queues_machines_or_when_it_registered_no_run(world,
                                                                                                                 monkeypatch):
    h, sha = _harness(world, monkeypatch)
    h.d.dry_run = True
    assert start(h.d, sha) is None and h.launched == []
    assert any(x.startswith(f"research queue vqueue: would launch train.sh {sha[:12]} m1") for x in world.logs), world.logs
    h.d.dry_run = False
    h.d.launch_locks = lambda repo, tip, machines: ([], "train: no slot")
    assert start(h.d, sha) is None and any(x.endswith("registered no run: train: no slot") for x in world.logs)
    h.d.on = ""
    with pytest.raises(ValueError, match=r"the queue's machines: .*\(`research\.queue\.flags_at\(repo, main\)\.on`\)"):
        start(h.d, sha)


# -- judge


def test_a_records_run_is_pending_while_it_runs_and_passes_once_its_records_say_the_same(world, monkeypatch):
    """Passed (exited 0, lean-audit passed in its steps.jsonl), it passes; the verdict is kept with the run that passed, and
    read from there."""
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    assert judge(h.d, rec) == RecordsRun(PENDING) and "verdict" not in rec
    _passes(h, rid, sha, reports={"pkg": {"review": ["guarantee T: printed differently, the same statement"]}})
    assert judge(h.d, rec) == RecordsRun(PASS)
    assert rec["verdict"] == {"state": PASS, "why": "", "run": rid}
    h.run_state.clear()                                                  # kept: no state is read again
    h.d.fetch = None
    assert judge(h.d, rec) == RecordsRun(PASS)


def test_a_records_run_that_failed_refuses_its_records_with_why(world, monkeypatch):
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", 1, None)
    h.evidence = [_steps_run(h.world.tmp, rid, {LEAN_STEP: "failed"})]
    got = judge(h.d, rec)
    assert (got.state, got.why) == (FAIL, f"it failed: {rid} failed rc=1") and rec["verdict"]["state"] == FAIL
    assert len(h.launched) == 1


@pytest.mark.parametrize("entries, codes, state", [
    (["Spot.SecondStagePass"], ["sampled"], INFRA),        # a cached build of a module the candidate doesn't change
    (["A"], ["sampled"], FAIL),                            # its own module (`pkg/A.lean`): the candidate answers for it
    (["Spot.SecondStagePass", "Spot.X"], ["sampled", "axioms"], FAIL),  # beside a failure of another kind
    ([None], ["sampled"], FAIL),                           # the sample couldn't run: check.py names no module
    (["Spot.SecondStagePass", None], ["sampled", "sampled"], FAIL),
    (["Spot.SecondStagePass"], ["sampled", "sampled"], FAIL),          # entries that don't pair with the codes
])
def test_a_records_run_that_failed_only_a_sampled_recompile_of_a_module_no_member_changes_is_infra(world, monkeypatch,
                                                                                                   entries, codes, state):
    """The sample holds a module's restored build to what its source compiles to, and the run that finds them differ evicts
    that cache entry: when that is all that failed it, and no member changes the module, it is infra, launched again once,
    and ejects nobody. One that changes the module, or a run that failed anything else too, refuses as before."""
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", 1, None)
    h.evidence = [_steps_run(h.world.tmp, rid, {LEAN_STEP: "failed"})]
    d, h.d.fetch, _ = _live_run(h.world.tmp, rid, sha, {})
    _report(d, rid, {"security/Properties": {"failure_codes": codes, "failure_entries": entries, "settled": False},
                     "security/Proofs": {"failure_codes": ["requires.sampled"], "failure_entries": ["../Properties"],
                                         "settled": False}}, passed=False)
    got = judge(h.d, rec)
    assert got.state == state and rec["verdict"]["state"] == state, got
    if state == INFRA:
        assert got.why.startswith("it failed only the sampled recompile of Spot.SecondStagePass, which no member changes"), got


def test_a_failed_records_run_whose_lean_report_cant_be_read_refuses_and_the_tick_goes_on(world, monkeypatch):
    """Reading whether only the sample failed it never raises out of `judge`: a report that can't be read leaves the failure the
    candidate's, as before, where a raise would end every pass of the loop on the same run."""
    import research.vqueue_records as R

    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", 1, None)
    h.evidence = [_steps_run(h.world.tmp, rid, {LEAN_STEP: "failed"})]
    monkeypatch.setattr(R, "lean_report", lambda *a: (_ for _ in ()).throw(OSError("gone")))
    got = judge(h.d, rec)
    assert (got.state, got.why) == (FAIL, f"it failed: {rid} failed rc=1"), got


def test_a_records_run_that_exited_0_without_passing_lean_audit_fails(world, monkeypatch):
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("done", 0, None)
    h.evidence = [_steps_run(h.world.tmp, rid, {LEAN_STEP: "skipped"})]
    assert judge(h.d, rec) == RecordsRun(FAIL, f"it failed: {rid} exited 0 without passing {LEAN_STEP}")


def test_a_records_run_its_machine_failed_runs_again_once_elsewhere_and_its_resend_failing_refuses(world, monkeypatch):
    """Killed (or lost, or out of disk or memory) is its machine's fault (`machine_fault`): it is launched again once, on the
    queue's other machines, and is pending; its resend failing too refuses."""
    h, sha = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", -9, None, None, "m1")
    assert judge(h.d, rec) == RecordsRun(PENDING) and h.launched == [(sha, "m1,m2", False), (sha, "m2", False)]
    (again,) = rec["ids"]
    assert again != rid and rec["resend"] and "verdict" not in rec
    assert any(f"the records run of candidate {sha[:12]} was killed, a machine's fault: again, once, on m2: {again}" in x
               for x in world.logs), world.logs
    h.run_state[again] = ("failed", -9, None, None, "m2")
    got = judge(h.d, rec)
    assert got.state == FAIL and again in got.why and len(h.launched) == 2


@pytest.mark.parametrize("on, again", [("big", "big"), ("big1,big2", "big2")])
def test_a_records_run_on_given_machines_launches_there_and_its_resend_after_a_machines_fault_stays_there(world, monkeypatch,
                                                                                                         on, again):
    """``on`` (a heavy candidate's machines): the records run launches on them and not on the queue's, its record keeps them,
    and its resend after its machine failed it goes on those it didn't run on, or on its one machine again, never on the
    queue's."""
    h, sha = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    rec = start(h.d, sha, on=on)
    (rid,) = rec["ids"]
    assert rec == {"ids": [rid], "tip": sha, "at": h.clock, "on": on} and h.launched == [(sha, on, False)]
    assert any(x.startswith(f"research queue vqueue: train.sh {sha[:12]} {on} --deferred") for x in world.logs), world.logs
    h.run_state[rid] = ("failed", -9, None, None, on.split(",")[0])
    rec = json.loads(json.dumps(rec))
    assert judge(h.d, rec) == RecordsRun(PENDING) and h.launched[1:] == [(sha, again, False)] and rec["resend"]


@pytest.mark.parametrize("rows, log, why", [
    ([{"step": LEAN_STEP, "status": "passed"}, {"step": "lean-suites", "status": "failed", "rc": 1}], "",
     f"failed after its {LEAN_STEP} passed"),
    ([{"step": LEAN_STEP, "status": "failed", "rc": 137}], "", "killed"),
    ([{"step": LEAN_STEP, "status": "failed", "rc": 1, "log": f"{LEAN_STEP}.log"}], "error: No space left on device\n",
     f"failed in {LEAN_STEP} by its machine (No space left on device)"),
], ids=["after-audit", "killed-step", "enospc"])
def test_a_records_run_that_exited_1_by_its_machines_fault_runs_again_once_elsewhere(world, monkeypatch, rows, log, why):
    """A records run that exited 1 failed by its machine when its run dir says so (`machine_fault`): lean-audit passed and a
    step after it failed, a step was killed, or a failed step's log says its machine ran out of disk."""
    h, sha = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", 1, None, None, "m1")
    (d := h.world.tmp / rid).mkdir()
    (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if log:
        (d / f"{LEAN_STEP}.log").write_text(log)
    h.evidence = [d]
    assert judge(h.d, rec) == RecordsRun(PENDING) and h.launched == [(sha, "m1,m2", False), (sha, "m2", False)]
    assert any(f"the records run of candidate {sha[:12]} was {why}, a machine's fault: again, once, on m2: {rec['ids'][0]}"
               in x for x in world.logs), world.logs


def test_a_records_run_lost_runs_again_once_elsewhere_and_its_resend_lost_refuses(world, monkeypatch):
    """A records run whose state can't be read for `LOST_AFTER_S` since its launch is lost (`Landing._lost`), a machine's
    fault as a killed one is: it runs again once elsewhere, and its resend lost too refuses."""
    h, sha = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("unknown", None, None, None, "m1")
    assert judge(h.d, rec) == RecordsRun(PENDING) and len(h.launched) == 1
    h.clock += LOST_AFTER_S + 1
    assert judge(h.d, rec) == RecordsRun(PENDING) and h.launched[1:] == [(sha, "m2", False)]
    (again,) = rec["ids"]
    assert any(f"the records run of candidate {sha[:12]} was lost, a machine's fault: again, once, on m2: {again}" in x
               for x in world.logs), world.logs
    h.run_state[again] = ("unknown", None, None, None, "m2")
    h.clock += LOST_AFTER_S + 1
    assert judge(h.d, rec) == RecordsRun(FAIL, f"it failed: {again} lost on its resend") and len(h.launched) == 2


def test_a_records_run_that_never_ran_or_registered_no_run_is_infra(world, monkeypatch, tmp_path):
    h, sha = _harness(world, monkeypatch)
    assert judge(h.d, None) == RecordsRun(INFRA, "it registered no run")
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", NOT_STARTED, None)
    assert judge(h.d, rec) == RecordsRun(INFRA, f"it never ran or was stopped ({rid})")
    h.d.launch_locks = lambda repo, tip, machines: {"dir": str(tmp_path / "launch"), "pid": 0}
    h.d.launched = lambda launch: (None, "train: abc on m1")
    detached = start(h.d, sha)
    assert detached["ids"] == [] and judge(h.d, detached) == RecordsRun(PENDING)
    h.clock += LAUNCH_LOST_S + 1
    got = judge(h.d, detached)
    assert got.state == INFRA and got.why.startswith("it registered no run: no run ids") and "launch" not in detached


def test_a_records_run_whose_launch_placed_nothing_for_its_machines_state_is_unplaced_infra(world, monkeypatch, tmp_path):
    """train.sh saying its check.py exited `UNPLACED_RC` (every machine skipped for its deadline, no ssh reaching it or the register's
    stopped mark) is infra marked `unplaced`, kept with the record, whether the launch or a resend after a machine's fault
    placed nothing; any other launch that registered no run is infra as before."""
    unplaced = ("check: --on m1,m2 refused: no machine can take it now: m1: its deadline is 142 min away, under the 150 min a "
                "full check takes; m2: its deadline is 142 min away, under the 150 min a full check takes; nothing launched\n"
                "train: check.py exited 75 before launching a run; see /tmp/train.log")
    h, sha = _harness(world, monkeypatch)
    h.d.launch_locks = lambda repo, tip, machines: {"dir": str(tmp_path / "launch"), "pid": 0}
    h.d.launched = lambda launch: ([], unplaced)
    rec = start(h.d, sha)
    got = judge(h.d, rec)
    assert (got.state, got.unplaced, got.why.startswith(f"its launch placed nothing: {unplaced}")) == (INFRA, True, True)
    assert judge(h.d, json.loads(json.dumps(rec))) == got
    h.d.launched = lambda launch: ([], "train: check.py exited 2 before launching a run; see /tmp/train.log")
    other = judge(h.d, start(h.d, sha))
    assert (other.state, other.unplaced, other.why.startswith("it registered no run: ")) == (INFRA, False, True)


def test_a_records_run_whose_resend_after_its_machines_fault_placed_nothing_is_unplaced_infra_not_a_refusal(world, monkeypatch):
    unplaced = "train: check.py exited 75 before launching a run; see /tmp/train.log"
    h, sha = _harness(world, monkeypatch)
    h.d.on = "m1,m2"
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    h.run_state[rid] = ("failed", -9, None, None, "m1")
    h.d.launch_locks = lambda repo, tip, machines: ([], unplaced)
    got = judge(h.d, rec)
    assert (got.state, got.unplaced, got.why) == (INFRA, True, f"it was killed, and its resend placed nothing: {unplaced}")


def test_a_passed_records_run_whose_report_cant_be_read_yet_is_pending_with_why_and_judged_again(world, monkeypatch):
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    _passes(h, rid, sha)
    fetch, h.d.fetch = h.d.fetch, lambda r, names: None
    got = judge(h.d, rec)
    assert got.state == PENDING and f"{rid} passed, but its Lean report ({merge.AUDIT}) can't be read yet" in got.why
    assert "verdict" not in rec
    h.d.fetch = fetch
    assert judge(h.d, rec) == RecordsRun(PASS)


def test_a_passed_records_run_that_regenerated_nothing_passes_and_makes_no_records_commit(world, monkeypatch):
    """Its candidate's records were fresh (`regenerated_locks` finds none): no commit is made, and the loop checks the
    candidate as built."""
    h, sha = _harness(world, monkeypatch)
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    _passes(h, rid, sha, {})
    assert judge(h.d, rec) == RecordsRun(PASS)
    refs = _git(h.q.workdir, "for-each-ref")
    assert commit(h.d, sha, rid, (1,)) is None and _git(h.q.workdir, "for-each-ref") == refs


def test_regenerated_records_that_change_what_a_guarantee_says_pass_and_their_records_commit_names_each_change(
        world, monkeypatch):
    """A package whose regenerated record changes what a guarantee says (its report's `statement_changes`: a guarantee's
    statement, a definition one reads, a listed premise) refuses nothing: the run passes, and its records commit carries every
    record it regenerated and names each change, its details aside, under its package with the owners the candidate's lock
    gives what it names, in the order it names them, each once, and `CI` for one naming nothing the lock gives an owner.  The
    spec DM shows each change once it lands."""
    lib = {"guarantees": {"W": {"owner": "@proofs"}}, "reads": {}}
    h, sha = _harness(world, monkeypatch, {**CHANGE, "lib/lean-audit.json": json.dumps(lib)})
    rec = start(h.d, sha)
    (rid,) = rec["ids"]
    review = ["guarantee U: changed", "  before:", "    theorem U : 1 = 1", "  after:", "    theorem U : 2 = 2",
              "definition Pkg.d (Pkg.M), read by T, U: changed", "assumption H: changed (its statement or a definition it reads)",
              "guarantee V: changed", "definition Pkg.e (Pkg.M): new"]
    _passes(h, rid, sha, {"pkg": REGENERATED, "lib": json.dumps({**lib, "reads": {"N": "1"}}) + "\n"},
            reports={"pkg": {"review": review, "statement_changes": True},
                     "lib": {"review": ["guarantee W: printed differently, the same statement"]}})
    assert judge(h.d, rec) == RecordsRun(PASS) and rec["verdict"] == {"state": PASS, "why": "", "run": rid}
    made, files, told = commit(h.d, sha, rid, (1,))
    assert files == ["lib/lean-audit.json", "pkg/lean-audit.json"] and told is None
    named = ["pkg: guarantee U: changed (@memory-accounting)",
             "pkg: definition Pkg.d (Pkg.M), read by T, U: changed (@proofs, @memory-accounting)",
             "pkg: assumption H: changed (its statement or a definition it reads) (@lean)",
             f"pkg: guarantee V: changed ({CI})", f"pkg: definition Pkg.e (Pkg.M): new ({CI})"]
    body = _git(h.q.workdir, "log", "-1", "--format=%B", made)
    assert body == lock_message("#1", rid, f"queue/{sha[:12]}", sha, [], files, named).strip(), body
    assert body.startswith(f"{LOCK_SUBJECT}#1\n\nWhat these records change of what a guarantee says, which the spec DM shows "
                           "once they land:\n" + "".join(f"  {n}\n" for n in named) + f"\nChecked: {rid} "), body
    assert re.search(rf"^Checked: {rid} ", body, re.M) and re.search(r"^Regenerated: \S", body, re.M)
    assert (_git(h.q.workdir, "show", f"{made}:pkg/lean-audit.json"), _vouched(h, made, rid)) == (REGENERATED.strip(), rid)


def test_a_records_commit_is_held_while_its_lean_report_cant_be_read_to_name_its_changes(world, monkeypatch):
    """Never a records commit naming none of the changes it makes: held, with why, in words that stay the same tick to tick."""
    import research.vqueue_records as R

    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha, reports={"pkg": {"review": ["guarantee T: changed"], "statement_changes": True}})
    refs = _git(h.q.workdir, "for-each-ref")
    monkeypatch.setattr(R, "lean_report", lambda *a: (_ for _ in ()).throw(OSError(f"gone: {h.world.tmp}/scratch-{len(refs)}")))
    got = commit(h.d, sha, rid, (1,))
    assert got == (f"{rid}'s Lean report ({merge.AUDIT}) or a lock it names can't be read (OSError), so a records commit "
                   "couldn't name what its records change of what a guarantee says") and got == commit(h.d, sha, rid, (1,)), got
    monkeypatch.setattr(R, "lean_report", lambda *a: None)
    assert commit(h.d, sha, rid, (1,)).startswith(f"{rid}'s Lean report ({merge.AUDIT}) or a lock it names can't be read "
                                                  "(QueueError)")
    assert _git(h.q.workdir, "for-each-ref") == refs


def test_a_records_commit_is_held_while_a_lock_whose_owners_it_names_cant_be_read(world, monkeypatch):
    """A lock of the candidate's that isn't JSON says no owner: its records commit is held, not made naming `CI` for them."""
    h, sha = _harness(world, monkeypatch, {**CHANGE, "pkg/lean-audit.json": "{"})
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha, reports={"pkg": {"review": ["guarantee T: changed"], "statement_changes": True}})
    refs = _git(h.q.workdir, "for-each-ref")
    assert commit(h.d, sha, rid, (1,)) == (f"{rid}'s Lean report ({merge.AUDIT}) or a lock it names can't be read "
                                           "(JSONDecodeError), so a records commit couldn't name what its records change of "
                                           "what a guarantee says")
    assert _git(h.q.workdir, "for-each-ref") == refs


# -- commit


def test_the_records_commit_is_a_lock_commit_on_the_candidate_which_the_merge_gate_vouches_for(world, monkeypatch):
    """The records the run regenerated, committed on top of the candidate as a lock commit (`lock_message`, `queue.IDENTITY`),
    in a scratch index: the clone's checkout, index and refs stay as they are.  The gate vouches for it against the run, and
    post_train reads its trailers."""
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha)
    wd = h.q.workdir
    head, status, refs = (_git(wd, *a) for a in (("rev-parse", "HEAD"), ("status", "--porcelain"), ("for-each-ref",)))
    made, files, told = commit(h.d, sha, rid, (1, 2))
    assert files == ["pkg/lean-audit.json"] and _git(wd, "rev-parse", f"{made}^@") == sha and told is None
    assert _git(wd, "show", f"{made}:pkg/lean-audit.json") == REGENERATED.strip()
    assert _git(wd, "diff", "--name-only", sha, made) == "pkg/lean-audit.json"
    body = _git(wd, "log", "-1", "--format=%B", made)
    assert body == lock_message("#1 #2", rid, f"queue/{sha[:12]}", sha, [], files).strip(), body
    assert body.startswith(f"Lock records regenerated for #1 #2\n\nChecked: {rid} (the lock run of `queue/{sha[:12]}` "
                           f"{sha[:12]}, passed by regenerating them)\nRegenerated: pkg/lean-audit.json"), body
    assert re.search(rf"^Checked: {rid} ", body, re.M) and re.search(r"^Regenerated: \S", body, re.M)
    assert _who(wd, made) == OWN == "research queue <queue@research.invalid> | research queue <queue@research.invalid>"
    assert _vouched(h, made, rid) == rid
    assert (_git(wd, "rev-parse", "HEAD"), _git(wd, "status", "--porcelain"), _git(wd, "for-each-ref")) == (head, status, refs)


def _on(repo, parent: str, files: dict[str, str]) -> str:
    """A commit on ``parent`` writing ``files``, made in a scratch index."""
    index = {**os.environ, "GIT_INDEX_FILE": str(repo.parent / "scratch-index"), **IDENTITY}
    run = lambda *a, **kw: subprocess.run(["git", "-C", str(repo), *a], env=index, check=True, capture_output=True,  # noqa: E731
                                          text=True, **kw).stdout.strip()
    run("read-tree", parent)
    for path, text in files.items():
        run("update-index", "--add", "--cacheinfo", f"100644,{run('hash-object', '-w', '--stdin', input=text)},{path}")
    return run("commit-tree", run("write-tree"), "-p", parent, "-m", "another member")


def test_lean_key_is_one_across_trees_differing_outside_their_lean_inputs_only(world, monkeypatch):
    """A file outside every Lean input leaves the key as it is; one in a Lean package's directory, or a Lean file, changes it."""
    h, sha = _harness(world, monkeypatch)
    wd = h.q.workdir
    plain, lean, notes = (_on(wd, sha, f) for f in ({"b.txt": "b\n"}, {"other/B.lean": "-- b\n"}, {"pkg/notes.txt": "n\n"}))
    assert lean_key(wd, sha) == lean_key(wd, plain) and same_inputs(wd, sha, plain)
    assert len({lean_key(wd, c) for c in (sha, lean, notes)}) == 3 and not same_inputs(wd, sha, notes)
    assert lean_key(wd, "0" * 40) is None and not same_inputs(wd, "0" * 40, "0" * 40)


def test_a_records_commit_carried_onto_another_base_holds_the_same_records_on_it_and_none_onto_other_lean_inputs(world,
                                                                                                             monkeypatch):
    """The records commit is made on the staged tree and vouched for there, then its files, byte for byte, are committed on
    top of ``onto``, whose Lean inputs are the staged tree's, its message saying where they were regenerated; onto a tree
    whose Lean inputs differ it raises, carrying nothing."""
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha)
    wd = h.q.workdir
    onto = _on(wd, sha, {"b.txt": "b\n"})
    made, files, told = commit(h.d, sha, rid, (1,), onto=onto)
    assert files == ["pkg/lean-audit.json"] and _git(wd, "rev-parse", f"{made}^@") == onto and told is None
    assert _git(wd, "diff", "--name-only", onto, made) == "pkg/lean-audit.json"
    assert _git(wd, "show", f"{made}:pkg/lean-audit.json") == REGENERATED.strip()
    body = _git(wd, "log", "-1", "--format=%B", made)
    assert body == lock_message("#1", rid, f"queue/{sha[:12]}", sha, [], files, onto=onto).strip(), body
    assert f"Carried from {sha[:12]} onto {onto[:12]}" in body and re.search(rf"^Checked: {rid} ", body, re.M)
    with pytest.raises(QueueError, match="Lean inputs aren't"):
        commit(h.d, sha, rid, (1,), onto=_on(wd, sha, {"pkg/notes.txt": "n\n"}))


def test_a_records_commit_whose_message_is_past_what_one_argument_holds_is_made_and_carried_whole(world, monkeypatch):
    """A message past the 128 KiB one argument holds (a rename's records name each declaration they change) is the records
    commit's and its carry's, whole."""
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    review = [f"definition Pkg.d{i} (Pkg.M): changed" for i in range(5000)]
    _passes(h, rid, sha, reports={"pkg": {"review": review, "statement_changes": True}})
    wd = h.q.workdir
    onto = _on(wd, sha, {"b.txt": "b\n"})
    made, files, _ = commit(h.d, sha, rid, (1,), onto=onto)
    body = _git(wd, "log", "-1", "--format=%B", made)
    named = [f"pkg: {line} ({CI})" for line in review]
    assert len(body.encode()) > 128 << 10
    assert body == lock_message("#1", rid, f"queue/{sha[:12]}", sha, [], files, named, onto=onto).strip()


def _but_who(repo, made: str) -> str:
    """Commit ``made`` as git stores it, without who made it and when: its tree, its parents and its message."""
    return re.sub(r"^(author|committer) .*\n", "", _git(repo, "cat-file", "commit", made), flags=re.M)


def test_a_records_commit_and_its_carry_are_made_as_the_author_the_rules_name_and_vouched_for_whoever_made_them(world,
                                                                                                               monkeypatch):
    """Where the queue's rules name an author (`Rules.author`) the records commit and its carry onto another base are that
    author's and committer's, and otherwise the commits the queue makes as `IDENTITY`: the same tree, parent and message.  The
    merge gate vouches for a records commit by its trailers and its records' bytes (`unvouched`, `merge.regenerated_parent`),
    so for the named author's, and still for one made as `IDENTITY` once the rules name another author."""
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha)
    wd, onto = h.q.workdir, _on(h.q.workdir, sha, {"b.txt": "b\n"})
    assert h.q.identity is IDENTITY
    own, files, _ = commit(h.d, sha, rid, (1,))
    own_carried, _, _ = commit(h.d, sha, rid, (1,), onto=onto)
    h.q._rules = Rules.parse(AUTHORED)                                # as the loop reads them at `main` (`World.at_main`)
    named, named_files, _ = commit(h.d, sha, rid, (1,))
    carried, _, _ = commit(h.d, sha, rid, (1,), onto=onto)
    assert [_who(wd, c) for c in (own, own_carried, named, carried)] == [OWN, OWN, NAMED, NAMED]
    assert files == named_files and _but_who(wd, own) == _but_who(wd, named) and _but_who(wd, own_carried) == _but_who(wd, carried)
    assert _vouched(h, named, rid) == _vouched(h, own, rid) == rid


def test_a_records_commit_carries_the_bookkeeping_its_records_run_repaired_and_tells_its_owners(world, monkeypatch):
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    d = _passes(h, rid, sha)
    packages = "UNWITNESSED = {\"pkg\": 2}\n"
    (d / "lean-audit" / "repaired" / "tests").mkdir(parents=True)
    (d / "lean-audit" / "repaired" / "tests" / "test_lean_packages.py").write_text(packages)
    warned = ["pkg: bookkeeping: H (@lean): listed under `open` on LEAN-1, due 2026-11-14 (open.unlisted)"]
    doc = json.loads((d / merge.AUDIT).read_text())
    (d / merge.AUDIT).write_text(json.dumps(doc | {"bookkeeping": warned, "repaired": {
        "tests/test_lean_packages.py": f"/workspace/research/runs/{rid}/lean-audit/repaired/tests/test_lean_packages.py"}}))
    made, files, told = commit(h.d, sha, rid, (1,))
    assert files == ["pkg/lean-audit.json", "tests/test_lean_packages.py"]
    body = _git(h.q.workdir, "log", "-1", "--format=%B", made)
    assert body == lock_message("#1", rid, f"queue/{sha[:12]}", sha, warned, files).strip(), body
    assert f"  {warned[0]}\n" in body and _vouched(h, made, rid) == rid
    assert told == (f"the lock run {rid} of `queue/{sha[:12]}` {sha[:12]} repaired bookkeeping that #1 brought, in "
                    f"{made[:12]}, each a warning for the next PR to fix: {warned[0]}", ("lean",))


def test_a_records_commit_is_held_while_its_records_cant_be_read_or_the_gate_wont_vouch_and_none_is_made_of_the_same(world,
                                                                                                                 monkeypatch):
    """Held, with why, in words that stay the same tick to tick (the loop rings each once); records the candidate holds
    already make no commit, as none regenerated makes none."""
    import research.vqueue_records as R

    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    d = _passes(h, rid, sha)
    (d / "lean-audit" / "audit-pkg" / "lean-audit.json").unlink()
    got = commit(h.d, sha, rid, (1,))
    assert isinstance(got, str) and got.startswith("its regenerated lock records can't be read: Unreadable"), got
    _passes(h, rid2 := start(h.d, sha)["ids"][0], sha, {"pkg": json.dumps(LOCKED)})
    assert commit(h.d, sha, rid2, (1,)) is None
    _passes(h, rid3 := start(h.d, sha)["ids"][0], f"{'0' * 40}")          # it ran on another tree
    got = commit(h.d, sha, rid3, (1,))
    assert isinstance(got, str) and got.startswith("the merge gate refuses its lock commit"), got
    monkeypatch.setattr(R, "regenerated_locks", lambda driver, rid, scratch: (
        {}, f"its regenerated lock records can't be read: OSError: [Errno 28] No space left on device: '{scratch / rid / 'pkg'}'"))
    got = commit(h.d, sha, rid, (1,))
    assert got == commit(h.d, sha, rid, (1,)) and got.endswith(f"device: '<scratch>/{rid}/pkg'"), got   # rung once, not each tick


def test_a_records_commit_is_held_while_no_lean_report_says_whether_lean_audit_regenerated_records_unless_it_was_skipped(
        world, monkeypatch):
    """Records neither the store nor the run dir on its node holds hold the records commit, with why, while lean-audit may
    have regenerated some (`lean_audit_ran`); a run whose steps.jsonl says lean-audit was skipped regenerated none, and makes
    no commit."""
    h, sha = _harness(world, monkeypatch)
    rid = start(h.d, sha)["ids"][0]
    _passes(h, rid, sha)
    h.d.fetch = lambda r, names: None
    refs = _git(h.q.workdir, "for-each-ref")
    assert commit(h.d, sha, rid, (1,)) == (f"its {merge.AUDIT}, which says whether it regenerated lock records, can't be read "
                                           "from the store or from its run dir on its node")
    h.evidence = [_steps_run(h.world.tmp / "skipped", rid, {LEAN_STEP: "skipped"})]
    assert commit(h.d, sha, rid, (1,)) is None and _git(h.q.workdir, "for-each-ref") == refs


def test_lean_audit_ran_reads_the_stored_result_and_takes_a_store_it_cant_read_as_ran(monkeypatch, tmp_path):
    """`lean_audit_ran` of a run whose result is in the store: lean-audit skipped or absent there regenerated nothing; a run
    the store can't be read of may have."""
    import types

    from research.vqueue_records import lean_audit_ran

    class Store:
        def get_attempt(self, rid):
            if rid == "unreadable":
                raise OSError("the store is down")
            return {"outputs": {"result": "sha512:r"}}

    monkeypatch.setattr(merge, "step_status", lambda store, rid, step: rid)
    d = types.SimpleNamespace(q=types.SimpleNamespace(store=Store()), repo=tmp_path, evidence=lambda repo, ids: [])
    assert [lean_audit_ran(d, r) for r in ("passed", "skipped", "absent", "unreadable")] == [True, False, False, True]
