"""`research queue vqueue --gate verdict` (`research.vqueue_loop.VERDICT_GATE`): a plain candidate lands on its members' land
verdicts and the quick tier on its own merge, `main`'s whole check follows it, and a red of that check reverts the one PR it
names or, naming none, sends plain candidates through the whole check until it passes.  The loop of `test_vqueue_loop` (its
`Env` and its faked check, `Runs`), with the quick tier faked on the same Landing (`Quick`)."""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path, PurePosixPath

import pytest

import research.vqueue_loop as L
from research import vqueue, vqueue_slim
from research.digest import REVERT_SUBJECT
from research.merge import REVERTS
from research.queue import DRIVE_FLAGS, DriveFlags, lowrisk
from test_queue import AUTHORED, NAMED, OWN, _git, _who
from test_vqueue_loop import NEW, Env, Runs, _acts, _main_to, _move, _row

#: drive.toml on `main` in these tests: the low-risk lane on, keeping Lean and the verifiers off it, and those two and a
#: device off the quick tier where the land verdicts gate
DRIVE = 'lowrisk_lane = true\nlowrisk_excludes = ["*.lean", "verity/core/"]\nverdict_excludes = ["verity/hardware/device/"]\n'
#: the checkout's root, whose drive.toml and tracked files the tests of what is plain on this tree read
ROOT = Path(__file__).resolve().parents[3]
#: a change failing suite pkg's new test
FAILING = {"pkg/tests/test_x.py": "def test_new():\n    assert False\n"}
#: policy.toml allowing suite pkg's new test to fail
ALLOWS_NEW = ('schema = "policy/v0"\n[[allow]]\nid = "suite pkg::tests/test_x.py::test_new"\nowner = "ci"\n'
              'expires = "2099-01-01T00:00:00Z"\nreason = "red; its fix is landing"\n')


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    e = Env(tmp_path, monkeypatch)
    _main_to(e, {DRIVE_FLAGS: DRIVE})
    return e


class Quick:
    """The quick tier faked under the real `vqueue_slim.start_quick` and its judge on ``runs``' Landing: each launch is run `q-N`,
    running until `end` writes its result.json as `quick_tier.py` writes it and ends it as the runner records its exit."""

    def __init__(self, loop: L.Loop, runs: Runs):
        self.runs, self.launches = runs, []
        d = loop.world.slim_driver()
        d.launch_quick = self.launch
        d.place_quick = lambda machines: (None, "")         # no machine's slots are read here: its sha picks one
        d.fetch = lambda rid, names: (runs.tmp / rid, {}) if (runs.tmp / rid / "result.json").is_file() else None

    def launch(self, repo, commit: str, base: str, machine: str):
        self.launches.append((commit, base, machine))
        self.runs.state[rid := f"q-{len(self.launches)}"] = ("running", None, None)
        return [rid], ""

    def end(self, sha: str, rows: tuple[dict, ...] = ()) -> None:
        n, (_, base, _) = [(n, x) for n, x in enumerate(self.launches, 1) if x[0] == sha][-1]
        (d := self.runs.tmp / f"q-{n}").mkdir(parents=True, exist_ok=True)
        failed = any(r["status"] == "failed" for r in rows)
        facts = {"kind": "quick-tier/v1", "head": sha, "base": base, "dirty": [], "lean": [], "changed": True,
                 "rc": 1 if failed else 0, "rows": list(rows), "logs": "out/logs", "error": None}
        (d / "result.json").write_text(json.dumps({"schema": "research/result/v0.1", "kind": "quick-tier/v1", "run_id": f"q-{n}",
                                                   "validation": {"status": "failed" if failed else "passed"}, "tier": facts}))
        self.runs.state[f"q-{n}"] = ("failed", 1, None) if failed else ("done", 0, None)


def _verdict(env: Env, monkeypatch, decide=vqueue.decide, gate: str | None = None, **kw) -> tuple[L.Loop, Runs, Quick]:
    """The loop under ``gate`` (`--gate verdict` unless given) with its check and quick tier faked."""
    loop = env.loop(decide, slim=vqueue_slim, gate=gate or L.VERDICT_GATE, **kw)
    runs = Runs(env, loop, monkeypatch)
    return loop, runs, Quick(loop, runs)


def _shards_of(runs: Runs, sha: str) -> list[dict]:
    return [kw for c, _, _, kw in runs.launches if c == sha]


def _landed(env: Env, monkeypatch, members: dict[int, dict[str, str]], **kw) -> tuple[L.Loop, Runs, Quick, str, str]:
    """``members`` built as one plain candidate that lands on the quick tier, `main`'s check below it passed: the loop, its
    fakes, the `main` it landed on and the candidate, now `main`, whose own check has started."""
    below = env.main()
    for n, files in members.items():
        env.put(n, files)
    loop, runs, quick = _verdict(env, monkeypatch, **kw)
    _, built, _ = loop.tick()
    sha = built["sha"]
    runs.end(below)
    quick.end(sha)
    assert "advance" in _acts(loop.tick()) and env.main() == sha
    assert _acts(loop.tick()) == ["slim"] and len(_shards_of(runs, sha)) == 3
    return loop, runs, quick, below, sha


def test_under_gate_verdict_a_plain_candidate_lands_on_its_land_verdicts_and_the_quick_tier_and_main_s_whole_check_follows(
        env, monkeypatch):
    """A candidate of two PRs, each with its own land verdict at its head and a low-risk change, runs the quick tier on its own
    merge, a `research run` on one of --on's machines, in place of the whole check: once it passed, the candidate lands, while
    `main`'s whole check still runs.  The next tick starts `main`'s whole check on the landed tip, every step of
    `AFTER_LANDING` as the --shards shards, against itself, logged as `main`'s, one record for the tip."""
    from research.landing import AFTER_LANDING

    main = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, {"b.txt": "2\n"})
    loop, runs, quick = _verdict(env, monkeypatch)
    below, built, started = loop.tick()
    sha = built["sha"]
    assert below["record"]["gate"] == "check" and below["sha"] == main
    assert started["record"]["gate"] == vqueue_slim.QUICK and started["record"]["ids"] == ["q-1"]
    assert started["why"] == "started: the quick tier, its members' land verdicts gating it"
    assert quick.launches == [(sha, main, f"m{int(sha[:8], 16) % 3 + 1}")] and _shards_of(runs, sha) == []
    assert _acts(loop.tick()) == [] and env.main() == main                      # it runs
    quick.end(sha)
    logged = loop.tick()
    assert _acts(logged) == ["slim", "advance", "on_main", "drop"] and env.main() == sha
    assert logged[0]["record"]["verdict"] == {"state": "pass", "passed": ["pytest"]}
    after = loop.tick()
    assert _acts(after) == ["slim"] and (after[0]["sha"], after[0]["base"], after[0]["members"]) == (sha, sha, [])
    assert after[0]["why"].startswith("started beside `main` after a landing on the quick tier")
    assert after[0]["record"]["gate"] == "check" and after[0]["record"]["groups"] == [["c-4"], ["c-5"], ["c-6"]]
    assert (after[0]["record"]["tip"], after[0]["record"]["base"]) == (sha, sha)
    assert [(c, kw["shard"]) for c, _, steps, kw in runs.launches[3:]] == [(sha, f"{k}/3") for k in (1, 2, 3)]
    assert all(steps == ",".join(AFTER_LANDING) for c, _, steps, _ in runs.launches)
    assert loop.tick() == [] and len(runs.launches) == 6                       # one record per landed tip
    runs.end(sha)
    assert [r["why"] for r in loop.tick()] == ["judged pass beside `main`"]
    assert not [r for r in env.lines() if r["action"] in ("revert", "fallback")] and not env.posts


@pytest.mark.parametrize("how", ["a Lean change", "a lowrisk_excludes path", "a verdict_excludes path",
                                 "no land verdict of its own"])
def test_under_gate_verdict_a_candidate_that_is_not_plain_still_takes_the_whole_check(env, monkeypatch, how):
    """A PR changing Lean or a path drive.toml's `lowrisk_excludes` or `verdict_excludes` names, or one taken on its ready
    mark alone with no land verdict at its head, makes its candidate take the whole check before `main`, as under `--gate
    check`: no quick tier."""
    files = {"a Lean change": {"Lib/A.lean": "def a := 1\n"}, "a lowrisk_excludes path": {"verity/core/v.py": "x = 1\n"},
             "a verdict_excludes path": {"verity/hardware/device/d.py": "x = 1\n"}, "no land verdict of its own": {"a.txt": "1\n"}}[how]
    head = env.put(1, files)
    if how == "no land verdict of its own":
        env.labels.verdicts[1, head] = []
    loop, runs, quick = _verdict(env, monkeypatch)
    _, built, started = loop.tick()
    sha = built["sha"]
    assert built["members"] == [1] and started["record"]["gate"] == "check" and quick.launches == []
    assert [kw["shard"] for kw in _shards_of(runs, sha)] == ["1/3", "2/3", "3/3"]


def test_under_gate_verdict_one_tick_builds_the_plain_prs_apart_from_one_taking_the_whole_check(env, monkeypatch):
    """Two plain PRs and, ranked between them, one changing a path `lowrisk_excludes` names: the plain two go in a candidate of
    their own on the quick tier, and the third in one above it that takes the whole check, both built in one tick."""
    main = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    env.put(3, {"c.txt": "3\n"})
    loop, runs, quick = _verdict(env, monkeypatch, depth=2, fill=2)
    logged = loop.tick()
    built = [r for r in logged if r["action"] == "build"]
    started = {r["sha"]: r["record"]["gate"] for r in logged if r["action"] == "slim"}
    assert [(b["members"], b["base"]) for b in built] == [([1, 3], main), ([2], built[0]["sha"])]
    assert [started[b["sha"]] for b in built] == [vqueue_slim.QUICK, "check"] and len(quick.launches) == 1


def test_under_gate_verdict_apart_a_candidate_needing_the_whole_check_is_checked_off_the_chain_and_lands_merged_again(
        env, monkeypatch):
    """With `apart`, the PR needing the whole check is built on `main` off the chain while the plain two land on the quick
    tier.  Once its whole check passed, its member is merged again onto the `main` they landed on, in its place (`repairs`),
    the quick tier gates that merge (`checked`), and it lands; the candidate checked apart is dropped for it, and `main`'s
    whole check follows the landing."""
    main = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    env.put(3, {"c.txt": "3\n"})
    loop, runs, quick = _verdict(env, monkeypatch, depth=3, fill=3, apart=True)
    logged = loop.tick()
    plain, apart = [r for r in logged if r["action"] == "build"]
    started = {r["sha"]: r["record"]["gate"] for r in logged if r["action"] == "slim"}
    assert [(b["members"], b["base"], b.get("apart")) for b in (plain, apart)] == [([1, 3], main, None), ([2], main, True)]
    assert (started[plain["sha"]], started[apart["sha"]]) == (vqueue_slim.QUICK, "check")
    runs.end(main)
    quick.end(plain["sha"])
    assert "advance" in _acts(loop.tick()) and env.main() == plain["sha"]
    runs.end(apart["sha"])
    logged = loop.tick()
    merged = next(r for r in logged if r["action"] == "build")
    assert (merged["base"], merged["members"], merged["repairs"], merged["checked"]) == (
        plain["sha"], [2], apart["sha"], apart["sha"])
    assert merged["why"] == f"its whole check passed apart: its members merged again onto {plain['sha'][:12]}, main's chain's top"
    tier = next(r for r in logged if r["action"] == "slim" and r["sha"] == merged["sha"])
    assert tier["record"]["gate"] == vqueue_slim.QUICK and quick.launches[-1][:2] == (merged["sha"], plain["sha"])
    quick.end(merged["sha"])
    logged = loop.tick()
    assert "advance" in _acts(logged) and env.main() == merged["sha"]
    assert next(r for r in logged if r["action"] == "drop" and r["sha"] == apart["sha"])["why"] == (
        f"its members are merged again in {merged['sha'][:12]}, on {plain['sha'][:12]}, which lands in its place")
    after = loop.tick()
    assert _acts(after) == ["slim"] and (after[0]["sha"], after[0]["base"], after[0]["record"]["gate"]) == (
        merged["sha"], merged["sha"], "check")


def test_under_gate_verdict_apart_a_candidate_merged_again_onto_other_lean_inputs_takes_the_whole_check(env, monkeypatch):
    """Merged again onto a `main` whose Lean inputs (`vqueue_slim.lean_key`) aren't those of the tree its whole check passed
    on, a candidate checked apart isn't `checked`: its merge takes the whole check in place, not the quick tier."""
    main = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    loop, runs, quick = _verdict(env, monkeypatch, depth=2, fill=2, apart=True)
    plain, apart = [r for r in loop.tick() if r["action"] == "build"]
    runs.end(main)
    quick.end(plain["sha"])
    assert "advance" in _acts(loop.tick()) and env.main() == plain["sha"]
    runs.end(apart["sha"])
    monkeypatch.setattr(vqueue_slim, "lean_key", lambda repo, commit: commit)
    logged = loop.tick()
    merged = next(r for r in logged if r["action"] == "build")
    assert (merged["base"], merged["repairs"], "checked" in merged) == (plain["sha"], apart["sha"], False)
    assert merged["why"] == (f"its whole check passed apart: its members merged again onto {plain['sha'][:12]}, main's "
                             "chain's top, whose Lean inputs aren't its tree's: the whole check")
    tier = next(r for r in logged if r["action"] == "slim" and r["sha"] == merged["sha"])
    assert tier["record"]["gate"] == "check" and merged["sha"] not in loop.checked


def test_under_gate_verdict_apart_a_candidate_merged_again_onto_a_top_adding_what_isn_t_plain_takes_the_whole_check(
        env, monkeypatch):
    """Merged again onto a `main` that a change drive.toml keeps off the plain path moved on since the candidate was built
    apart, the candidate isn't `checked`: its whole check passed on a tree without that change, so its merge takes the whole
    check in place, not the quick tier."""
    main = env.main()
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    loop, runs, quick = _verdict(env, monkeypatch, apart=True)
    (apart,) = [r for r in loop.tick() if r["action"] == "build"]
    assert apart.get("apart") and apart["base"] == main
    runs.end(main)
    top = _main_to(env, {"verity/core/w.py": "y = 1\n"})
    runs.end(apart["sha"])
    logged = loop.tick()
    merged = next(r for r in logged if r["action"] == "build")
    assert (merged["base"], merged["members"], merged["repairs"], "checked" in merged) == (top, [2], apart["sha"], False)
    assert merged["why"] == (f"its whole check passed apart: its members merged again onto {top[:12]}, main's chain's top, "
                             "which adds over its base what isn't plain: the whole check")
    tier = next(r for r in logged if r["action"] == "slim" and r["sha"] == merged["sha"])
    assert tier["record"]["gate"] == "check" and merged["sha"] not in loop.checked and quick.launches == []


def test_under_gate_verdict_apart_two_candidates_merged_again_one_onto_the_other_take_the_whole_check(env, monkeypatch):
    """Two candidates needing the whole check, each built apart on `main` while a plain one lands: the first merged again
    onto the plain top is `checked` (the top adds only plain changes), and the second, merged again onto the first's merge,
    isn't, since that adds the first's change, which its whole check never saw: the pair isn't landed on checks run apart."""
    main = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    env.put(3, {"verity/core/w.py": "y = 1\n"})
    loop, runs, quick = _verdict(env, monkeypatch, batch=1, depth=3, fill=3, apart=True)
    plain, *aparts = [r for r in loop.tick() if r["action"] == "build"]
    assert [(b["members"], b["base"], b.get("apart")) for b in (plain, *aparts)] == [
        ([1], main, None), ([2], main, True), ([3], main, True)]
    runs.end(main)
    quick.end(plain["sha"])
    assert "advance" in _acts(loop.tick()) and env.main() == plain["sha"]
    for a in aparts:
        runs.end(a["sha"])
    first = next(r for r in loop.tick() if r["action"] == "build")
    assert (first["base"], first["repairs"], first["checked"]) == (plain["sha"], aparts[0]["sha"], aparts[0]["sha"])
    second = next(r for r in loop.tick() if r["action"] == "build")
    assert (second["base"], second["repairs"], "checked" in second) == (first["sha"], aparts[1]["sha"], False)
    assert second["why"].endswith("which adds over its base what isn't plain: the whole check")
    assert first["sha"] in loop.checked and second["sha"] not in loop.checked


def test_under_gate_verdict_apart_a_candidate_checked_apart_on_main_as_it_still_is_lands_as_built(env, monkeypatch):
    """With nothing landed since it was built, a candidate whose whole check passed apart goes onto main's chain as built,
    with a `commit` line and no build, and lands on that check the next tick."""
    main = env.main()
    env.put(2, {"verity/core/v.py": "x = 1\n"})
    loop, runs, quick = _verdict(env, monkeypatch, apart=True)
    (apart,) = [r for r in loop.tick() if r["action"] == "build"]
    assert apart.get("apart") and apart["base"] == main
    runs.end(main)
    runs.end(apart["sha"])
    logged = loop.tick()
    assert [(r["action"], r["why"]) for r in logged if r["action"] in ("commit", "build")] == [
        ("commit", "its whole check passed apart: on main's chain as built")]
    assert "advance" in _acts(loop.tick()) and env.main() == apart["sha"] and quick.launches == []


def test_under_gate_verdict_apart_a_candidate_checked_apart_whose_member_no_longer_merges_goes_back_to_building(
        env, monkeypatch):
    """A plain PR lands while the PR needing the whole check, changing the same file, is checked apart; once that check
    passed, its member doesn't merge onto the new `main`: the candidate is dropped, nothing lands for it, and its owner is
    told it is left out until it merges."""
    main = env.main()
    env.put(1, {"x.txt": "1\n"})
    env.put(2, {"x.txt": "2\n", "verity/core/v.py": "x = 1\n"})
    loop, runs, quick = _verdict(env, monkeypatch, depth=2, fill=2, apart=True)
    plain, apart = [r for r in loop.tick() if r["action"] == "build"]
    assert (plain["members"], apart["members"], apart.get("apart")) == ([1], [2], True)
    runs.end(main)
    quick.end(plain["sha"])
    assert "advance" in _acts(loop.tick()) and env.main() == plain["sha"]
    runs.end(apart["sha"])
    logged = loop.tick()
    drop = next(r for r in logged if r["action"] == "drop" and r["sha"] == apart["sha"])
    assert drop["why"] == (f"its whole check passed apart, but not every member merges onto {plain['sha'][:12]}, main's "
                           "chain's top, at the head it was checked at: its members are built again")
    assert [r["number"] for r in logged if r["action"] == "skip"] == [2] and env.main() == plain["sha"]
    assert not [r for r in logged if r["action"] == "build" and r.get("checked")]


def _tree_drive(**lists: list[str] | None) -> str:
    """drive.toml on `main` with the low-risk lane on and this tree's own `lowrisk_excludes`, `verdict_excludes` and
    `verdict_plain`, but each ``lists`` names: that list in its place, or, as None, left out."""
    real = tomllib.loads((ROOT / DRIVE_FLAGS).read_text())
    keys = {k: real[k] for k in ("lowrisk_excludes", "verdict_excludes", "verdict_plain")} | lists
    return "lowrisk_lane = true\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in keys.items() if v is not None)


@pytest.mark.parametrize("what, files, gate", [
    ("a doc", {"GLOSSARY.md": "x\n"}, vqueue_slim.QUICK),
    ("a benchmark", {"calibration/census/README.md": "x\n"}, vqueue_slim.QUICK),
    ("the circuit language", {"verity/circuits/program.py": "x = 1\n"}, "check"),
    ("the root's tests", {"tests/test_tree.py": "x = 1\n"}, vqueue_slim.QUICK),
    ("a verifier", {"verity/protocols/accounting/compute/pouw/verifier/audit.py": "x = 1\n"}, "check"),
    ("a device", {"verity/protocols/run/verifier/live_challenger/auditor.py": "x = 1\n"}, "check"),
    ("a Lean source", {"Lib/A.lean": "def a := 1\n"}, "check"),
    ("a lock", {"pkg/lean-audit.json": "{}\n"}, "check"),
    ("a move", {"c.txt": None, "moved/c.txt": "c\n", "a.txt": "moved/c\n"}, "check"),
    ("the loop", {"tools/research/src/research/vqueue_loop.py": "x = 1\n"}, vqueue_slim.QUICK),
    ("the verifier machine", {"tools/research/src/research/pods/nebius/verifier/setup.sh": "x\n"}, "check"),
], ids=["a doc", "a benchmark", "the circuit language", "the root's tests", "a verifier", "a device", "a Lean source",
        "a lock", "a move", "the loop", "the verifier machine"])
def test_under_gate_verdict_what_is_plain_is_what_the_tree_s_lowrisk_excludes_and_verdict_excludes_both_leave(
        env, monkeypatch, what, files, gate):
    """`main`'s drive.toml holds this tree's own `lowrisk_excludes`, `verdict_plain` and `verdict_excludes`.  A PR with a land
    verdict of its own that changes a doc, a benchmark, the root's tests or the loop's own code (an entry of `verdict_plain`)
    is plain, and its candidate takes the quick tier.  One changing the circuit language, a verifier, a device, a Lean source,
    a lock or the verifier machine's deployment the research tool holds takes the whole check, the gate reading what the
    low-risk lane keeps off but `verdict_plain` and adding `verdict_excludes`, as does a move, whatever it touches."""
    _main_to(env, {DRIVE_FLAGS: _tree_drive()})
    if what == "a move":
        _move(env, 1, files)
    else:
        env.put(1, files)
    loop, runs, quick = _verdict(env, monkeypatch)
    logged = loop.tick()
    built = next(r for r in logged if r["action"] == "build")
    started = next(r for r in logged if r["action"] == "slim" and r["sha"] == built["sha"])
    assert built["members"] == [1] and started["record"]["gate"] == gate
    assert (len(quick.launches), len(_shards_of(runs, built["sha"]))) == ((1, 0) if gate == vqueue_slim.QUICK else (0, 3))


def test_under_gate_verdict_no_file_of_the_tree_the_low_risk_lane_keeps_off_is_plain_nor_any_verifier_or_device(
        env, monkeypatch):
    """Over this tree's drive.toml and every file the checkout tracks, one ready PR changing each with a land verdict of its
    own: none whose file `lowrisk_excludes` keeps off the low-risk lane is plain, except a file only entries of
    `verdict_plain` keep off, nor any changing non-test Python under a `verifier/` or `device/` directory, so a Python
    verifier that drifts from its Lean takes the whole check before it lands.  A verifier, a device, the code an auditor's
    device runs, the verifier machine's deployment and the Lean check are not plain; a doc, a benchmark, infra/, the agent
    guard, the research tool's CLI, the move tool and the check are."""
    files = _git(ROOT, "ls-files").splitlines()
    _main_to(env, {DRIVE_FLAGS: _tree_drive()})
    loop, _, _ = _verdict(env, monkeypatch)
    ready = [vqueue.Ready(n, f"{n:040x}", frozenset({f})) for n, f in enumerate(files, 1)]
    loop.world.reviewed = {x.number for x in ready}
    plain = {files[n - 1] for n in loop._plain(ready, env.main())}
    flags = DriveFlags.parse((ROOT / DRIVE_FLAGS).read_text())
    gate = [x for x in flags.lowrisk_excludes if x not in flags.verdict_plain]
    kept = {f for f in files if not lowrisk([f], gate)}
    assert flags.verdict_plain and kept and not kept & plain, (
        f"plain though the low-risk lane keeps them off by more than `verdict_plain`: {sorted(kept & plain)[:10]}")
    freed = {f for f in files if not lowrisk([f], flags.lowrisk_excludes) and lowrisk([f], gate)}
    assert freed and freed <= plain
    audited = {f for f in files if f.endswith(".py") and {"verifier", "device"} & set(f.split("/")[:-1])
               and "tests" not in f.split("/") and not PurePosixPath(f).name.startswith("test_")}
    assert audited and not audited & plain, f"plain verifier or device Python: {sorted(audited & plain)[:10]}"
    whole = {"verity/protocols/accounting/compute/pouw/verifier/audit.py", "verity/protocols/run/verifier/live_challenger/auditor.py",
             "tools/verity/lean/check.py", "tools/research/src/research/pods/nebius/verifier/setup.sh",
             "benchmarks/one_stage/a5.py", "verity/protocols/accounting/network/attester/network_attester_serve.py",
             "benchmarks/poub_session/auditor_line.py"}
    quick = {"GLOSSARY.md", "calibration/census/README.md", "infra/README.md", "tools/agent-guard/boot.sh",
             "tools/research/src/research/cli.py", "tools/check/check.py", "tools/move/restack.py"}
    assert whole | quick <= set(files) and not whole & plain and quick <= plain


@pytest.mark.parametrize("absent", ["lowrisk_excludes", "verdict_excludes"])
def test_under_gate_verdict_with_either_list_absent_at_main_no_candidate_is_plain(env, monkeypatch, absent):
    """`main`'s drive.toml holds this tree's lists but for one, left out: the gate fails closed, and a PR changing a doc, with
    a land verdict of its own, takes the whole check before it lands.  `verdict_plain` goes with `lowrisk_excludes`, whose
    entries it lists."""
    _main_to(env, {DRIVE_FLAGS: _tree_drive(**{absent: None}, **({"verdict_plain": None} if absent == "lowrisk_excludes" else {}))})
    env.put(1, {"GLOSSARY.md": "x\n"})
    loop, runs, quick = _verdict(env, monkeypatch)
    logged = loop.tick()
    built = next(r for r in logged if r["action"] == "build")
    started = next(r for r in logged if r["action"] == "slim" and r["sha"] == built["sha"])
    assert built["members"] == [1] and started["record"]["gate"] == "check" and quick.launches == []
    assert loop.plain == {}


def test_under_gate_verdict_a_plain_candidate_whose_quick_tier_fails_is_a_red_of_its_own_and_ejects_its_member(env, monkeypatch):
    """The quick tier fails suite pkg's new test: the candidate fails on step pytest as a check's failure of it reads, so its
    member, whose change meets the failing test, is ejected and the other built again, as under `--gate check`."""
    main = env.main()
    head = env.put(1, FAILING)
    env.put(2, {"a.txt": "1\n"})
    loop, runs, quick = _verdict(env, monkeypatch)
    _, built, _ = loop.tick()
    sha = built["sha"]
    runs.end(main)
    quick.end(sha, (_row(NEW),))
    logged = loop.tick()
    assert _acts(logged)[:4] == ["slim", "slim", "eject", "drop"] and env.main() == main and env.withdrawn == [(1, head)]
    (failed,) = logged[1]["record"]["verdict"]["failed"]
    assert (failed["task"], failed["tests"], failed["named"], failed["kind"]) == (
        "step pytest", [f"pkg::{NEW}"], ["pkg/tests/test_x.py"], "own")


def test_under_gate_verdict_a_plain_candidate_whose_quick_tier_fails_only_on_what_an_allowance_at_main_covers_lands(
        env, monkeypatch):
    """The quick tier fails suite pkg's new test, which an unexpired allowance of policy.toml at `main` covers.  Its run judged
    itself with no policy, so it exited 1 and the runner recorded it `failed`: the candidate lands on it as on a pass, and the
    tier is never taken for infra and started again."""
    main = _main_to(env, {"tools/check/policy.toml": ALLOWS_NEW})
    env.put(1, FAILING)
    loop, runs, quick = _verdict(env, monkeypatch)
    _, built, _ = loop.tick()
    sha = built["sha"]
    runs.end(main)
    quick.end(sha, (_row(NEW),))
    assert runs.state["q-1"][:2] == ("failed", 1)
    logged = loop.tick()
    assert _acts(logged) == ["slim", "slim", "advance", "on_main", "drop"] and env.main() == sha and len(quick.launches) == 1
    tier = next(r for r in logged if r["action"] == "slim" and r["sha"] == sha)
    assert tier["record"]["verdict"] == {"state": "pass", "passed": ["pytest"]}


def test_under_gate_verdict_a_quick_tier_that_ended_in_infra_is_started_again_on_another_machine(env, monkeypatch):
    """A plain candidate's quick tier ends with no report of the tier: infra, no red.  The loop starts it again, as it starts
    a check again, on another of the queue's machines than the one it ended so on, and the candidate lands on that one."""
    below = env.main()
    env.put(1, {"a.txt": "1\n"})
    loop, runs, quick = _verdict(env, monkeypatch)
    _, built, started = loop.tick()
    sha = built["sha"]
    runs.end(below)
    (d := runs.tmp / "q-1").mkdir(parents=True)
    (d / "result.json").write_text("{}")
    runs.state["q-1"] = ("done", 1, None)
    logged = loop.tick()
    assert _acts(logged)[-2:] == ["retry", "slim"] and env.main() == below
    again = logged[-1]["record"]
    assert (again["gate"], again["ids"]) == (vqueue_slim.QUICK, ["q-2"]) and logged[-1]["why"].startswith("started again")
    (first, second) = (m for _, _, m in quick.launches)
    assert first == started["record"]["on"] and second == again["on"] and second != first
    quick.end(sha)
    assert "advance" in _acts(loop.tick()) and env.main() == sha


def test_under_gate_verdict_a_quick_tier_goes_to_the_machine_with_a_free_check_slot_and_by_its_sha_when_none_can_be_read(
        env, monkeypatch):
    """A plain candidate's quick tier takes the queue's machine `Landing.place_quick` finds a free check slot on, not the one
    its sha picks, so it doesn't wait in one machine's line while another's slots stand free; started again after infra, it
    is placed among the machines its tier before didn't err on; with no machine's slots read, its sha picks one."""
    below = env.main()
    env.put(1, {"a.txt": "1\n"})
    loop, runs, quick = _verdict(env, monkeypatch)
    d, asked, free = loop.world.slim_driver(), [], ["m3"]
    d.place_quick = lambda machines: asked.append(machines) or ((m, "a check slot is free there") if (m := free[0]) else
                                                                 (None, "no machine's slots could be read"))
    _, built, started = loop.tick()
    sha = built["sha"]
    assert (asked, started["record"]["on"], quick.launches[-1][2]) == (["m1,m2,m3"], "m3", "m3")
    runs.end(below)
    (r := runs.tmp / "q-1").mkdir(parents=True)
    (r / "result.json").write_text("{}")
    runs.state["q-1"] = ("done", 1, None)
    free[0] = None
    again = loop.tick()[-1]["record"]
    assert asked[-1] == "m1,m2" and again["on"] == ["m1", "m2"][int(sha[:8], 16) % 2], (asked, again)


def test_under_gate_verdict_a_quick_tier_its_machine_refused_is_started_again_on_the_other_machines(
        env, monkeypatch, tmp_path):
    """A quick tier whose launch its machine refused (a stopped machine refuses a run sent at it by name, so it registers
    none) keeps that machine as ``erred_on``, as a tier that ran and ended without its facts does: started again, it goes
    elsewhere, so a candidate whose sha picks a stopped machine doesn't go back to it at every retry."""
    env.main()
    env.put(1, {"a.txt": "1\n"})
    loop, _runs, _quick = _verdict(env, monkeypatch)
    d, asked, launches, read = loop.world.slim_driver(), [], [], loop.world.slim_driver().launched
    d.place_quick = lambda machines: asked.append(machines) or (None, "")
    d.launch_quick = lambda repo, commit, base, machine: launches.append(machine) or {
        "dir": str(tmp_path / f"quick-{len(launches)}"), "pid": 1, "quick": True}
    d.launched = lambda got: ([], "research run: refused: it is marked stopped (the register)") if got.get("quick") else read(got)
    _, _built, started = loop.tick()
    first = started["record"]["on"]
    loop.tick()
    others = [m for m in ("m1", "m2", "m3") if m != first]
    assert asked == ["m1,m2,m3", ",".join(others)] and launches[0] == first and launches[1] in others, (asked, launches)


def test_place_quick_takes_queue_place_s_pick_among_the_machines_given_and_none_when_it_can_t_read_or_picks_elsewhere(
        monkeypatch, tmp_path):
    """`landing.place_quick` is `queue.place` over the machines given, with priority as the quick tier runs: its pick and why;
    (None, why) when that pick is none of them (a research pool), it picked none, or reading broke."""
    import research.queue as Q
    from research.landing import place_quick

    picks, asked = [("m2", "m2 has a free check slot", [], 0), ("m1:research", "spilled", [], 0), (None, "none read", [], 0)], []
    monkeypatch.setattr(Q, "place", lambda spec, repo, priority=False: asked.append(priority) or picks.pop(0))
    assert place_quick(tmp_path, "m1,m2") == ("m2", "m2 has a free check slot")
    assert place_quick(tmp_path, "m1,m2") == (None, "spilled")
    assert place_quick(tmp_path, "m1,m2") == (None, "none read")
    assert asked == [True, True, True]
    monkeypatch.setattr(Q, "place", lambda spec, repo, priority=False: 1 / 0)
    assert place_quick(tmp_path, "m1,m2") == (None, "its slots couldn't be read: ZeroDivisionError: division by zero")


def test_the_loops_quick_tier_is_placed_by_the_check_py_of_the_tree_it_runs_from_not_its_clones_checkout(monkeypatch, tmp_path):
    """The queue's clone keeps whatever it last checked out, which nothing moves: a check.py there can be weeks old and read no
    machine's slots, so every quick tier went by its sha, onto a stopped machine as often as not.  The loop places by its own
    tree's (`OWN_TREE`, whose train.sh it launches by)."""
    import types

    import research.landing as L

    got = []
    monkeypatch.setattr(L, "place_quick", lambda repo, machines: got.append((repo, machines)) or ("m1", "free"))
    d = L.Landing(types.SimpleNamespace(auth=(), workdir=tmp_path), on="m1,m2")
    assert d.place_quick("m1,m2") == ("m1", "free") and got == [(L.OWN_TREE, "m1,m2")]
    assert (L.OWN_TREE / "tools" / "check" / "check.py").is_file() and L.OWN_TRAIN.is_file()


def test_under_gate_verdict_a_plain_candidate_falls_back_to_the_whole_check_once_a_member_has_no_land_verdict(env, monkeypatch):
    """A member's land verdict is gone from its head while its candidate's quick tier runs: the candidate isn't plain, so its
    whole check starts in the quick tier's place."""
    env.put(1, {"a.txt": "1\n"})
    head = env.put(2, {"b.txt": "2\n"})
    loop, runs, quick = _verdict(env, monkeypatch, batch=2)
    _, built, started = loop.tick()
    sha = built["sha"]
    assert started["record"]["gate"] == vqueue_slim.QUICK
    env.labels.verdicts[2, head] = []
    logged = [r for r in loop.tick() if r.get("sha") == sha and r["action"] == "slim"]
    assert logged and logged[0]["record"]["gate"] == "check" and len(_shards_of(runs, sha)) == 3


@pytest.mark.parametrize("rules, who", [(None, OWN), (AUTHORED, NAMED)], ids=["as its own", "as the rules' author"])
def test_under_gate_verdict_a_red_of_main_s_check_naming_one_pr_reverts_it_and_holds_the_ready_prs_meeting_its_failure(
        env, monkeypatch, rules, who):
    """Two PRs land on the quick tier; `main`'s whole check on their tip then fails suite pkg's new test, whose reads only #2's
    change meets.  The loop reverts #2's merge on `main` (`git revert -m 1`, git's message, which drive's readers read),
    pushed as it lands a candidate, with a `revert` line saying why; rings ci and #2's owner; and holds the ready PR whose
    change meets what the failure read until `main`'s check passes again, building the other.  Once the revert's check
    passes, the held PR is built.  The revert is the queue's own commit, or the author's the rules at `main` name
    (`Rules.author`), as its merges are."""
    if rules:
        _main_to(env, {"ci/queue.toml": rules})
    seen: list = []
    loop, runs, quick, below, sha = _landed(env, monkeypatch, {1: {"a.txt": "1\n"}, 2: FAILING},
                                            decide=lambda s: seen.append(s) or vqueue.decide(s))
    merges = dict(line.split(" ", 1) for line in _git(env.o.origin, "log", "--first-parent", "--format=%H %s", f"{below}..{sha}")
                  .splitlines())
    two = next(m for m, s in merges.items() if s.startswith("Queue: #2"))
    runs.end(sha, 2, "pytest", rows=(_row(NEW),))
    env.put(3, {"pkg/tests/test_z.py": "def test_z():\n    pass\n"})
    env.put(4, {"c.txt": "1\n"})
    logged = loop.tick()
    assert _acts(logged) == ["slim", "revert"]
    rev = logged[1]
    assert (rev["red"], rev["passed"], rev["number"], rev["merge"], rev["landed"]) == (sha, below, 2, two, [1, 2])
    assert rev["why"] == "#2's change meets what step pytest read, and no other's landed since" and rev["done"]
    assert env.main() == rev["sha"] and _git(env.o.origin, "rev-parse", f"{rev['sha']}^@").split() == [sha]
    assert _who(env.o.origin, rev["sha"]) == _who(env.o.origin, two) == who
    message = _git(env.o.origin, "log", "-1", "--format=%B", rev["sha"])
    assert REVERT_SUBJECT.match(message) and REVERT_SUBJECT.match(message)[1] == "2" and REVERTS.findall(message) == [two]
    assert f"changes made to {_git(env.o.origin, 'rev-parse', f'{two}^1')}." in message
    files = _git(env.o.origin, "ls-tree", "-r", "--name-only", rev["sha"]).split()
    assert "pkg/tests/test_x.py" not in files and "a.txt" in files
    assert len(env.posts) == 1 and env.posts[0].endswith(rev["text"]) and rev["to"][0] == "@ci"
    assert "reverted as" in rev["text"] and "#3" in rev["text"] and "#4" not in rev["text"]
    logged = loop.tick()                                                      # the revert's own check starts, #4 is built
    built = [r for r in logged if r["action"] == "build"]
    assert [r["members"] for r in built] == [[4]] and "revert" not in _acts(logged)
    held = {n: why for n, _, why in seen[-1].left}
    assert held[3].startswith(f"held: `main`'s check at {sha[:12]} failed step pytest") and 4 not in held
    runs.end(rev["sha"])
    loop.tick()
    assert 3 not in {n for n, _, _ in seen[-1].left} and 3 in {x.number for x in seen[-1].ready}
    assert len([r for r in env.lines() if r["action"] == "revert"]) == 1 and len(env.posts) == 1


def test_under_gate_verdict_a_ready_pr_held_for_main_s_red_has_a_leave_line_as_any_marked_pr_left_out_has(env, monkeypatch):
    """A ready PR whose change meets what `main`'s red check read is held out of every candidate, and the loop logs it as it
    logs any marked PR its candidates leave out: one `leave` line at its head, with a cause that stays the same while the
    red holds and the reason its owner reads, so the time it waits is counted under that cause."""
    loop, runs, quick, below, sha = _landed(env, monkeypatch, {1: {"a.txt": "1\n"}, 2: FAILING}, left_out=vqueue.left_out)
    runs.end(sha, 2, "pytest", rows=(_row(NEW),))
    h3 = env.put(3, {"pkg/tests/test_z.py": "def test_z():\n    pass\n"})
    env.put(4, {"c.txt": "1\n"})
    loop.tick()
    loop.tick()
    (leave,) = [r for r in env.lines() if r["action"] == "leave"]
    assert (leave["number"], leave["heads"], leave["cause"]) == (3, [h3], L.MAIN_FAILED)
    assert leave["why"].startswith(f"held: `main`'s check at {sha[:12]} failed step pytest")


@pytest.mark.parametrize("how", ["two PRs meet what it read", "nothing bounds what it read"])
def test_under_gate_verdict_a_red_of_main_s_check_naming_no_one_pr_reverts_none_and_sends_plain_candidates_through_the_check(
        env, monkeypatch, how):
    """`main`'s whole check on two PRs landed on the quick tier fails where no one PR can be named: both changes meet what suite
    pkg read, or a step failed whose reads nothing bounds.  Nothing is reverted, a `fallback` line says why, ci is rung with
    the failed steps once, no PR is held, and a plain candidate now takes the whole check before `main`, until `main`'s check
    passes again."""
    loop, runs, quick, below, sha = _landed(env, monkeypatch, {1: {"pkg/tests/test_y.py": "def test_y():\n    pass\n"}, 2: FAILING})
    if how == "two PRs meet what it read":
        runs.end(sha, 2, "pytest", rows=(_row(NEW),))
    else:
        runs.end(sha, 1, "lean-build", log="error: build failed\n")
    env.put(3, {"pkg/tests/test_z.py": "def test_z():\n    pass\n"})
    logged = loop.tick()
    assert _acts(logged)[:2] == ["slim", "fallback"] and env.main() == sha
    fallback = logged[1]
    assert (fallback["red"], fallback["passed"], fallback["members"]) == (sha, below, [1, 2]) and fallback["done"]
    assert fallback["why"] == ("#1, #2 each meet what they read" if how == "two PRs meet what it read" else
                               "nothing bounds what step lean-build read")
    assert len(env.posts) == 1 and env.posts[0].endswith(fallback["text"]) and fallback["to"] == ["@ci"]
    assert "No PR is reverted" in fallback["text"] and ("step pytest" in fallback["text"] or "step lean-build" in fallback["text"])
    built = next(r for r in logged if r["action"] == "build")
    started = next(r for r in logged if r["action"] == "slim" and r["sha"] == built["sha"])
    assert built["members"] == [3] and started["record"]["gate"] == "check" and len(quick.launches) == 1
    assert not [r for r in env.lines() if r["action"] == "revert"]
    assert _acts(loop.tick()) == [] and len(env.posts) == 1                     # rung once
    runs.end(built["sha"])
    assert "advance" in _acts(loop.tick()) and env.main() == built["sha"]
    env.put(4, {"c.txt": "1\n"})
    logged = loop.tick()
    started = next(r for r in logged if r["action"] == "slim" and r["members"] == [4])
    assert started["record"]["gate"] == vqueue_slim.QUICK                      # `main`'s check passed: plain again


def test_under_gate_check_a_red_of_main_s_check_reverts_nothing_holds_nothing_and_quick_tiers_nothing(env, monkeypatch):
    """The flag off: under `--gate check` the same PRs take the whole check, land on it, and a red of `main`'s own check after is
    what it is today: no revert, no fallback, no hold, no quick tier, `main` unmoved, and the PR meeting the failure built."""
    below = env.main()
    env.put(1, {"a.txt": "1\n"})
    env.put(2, FAILING)
    loop, runs, quick = _verdict(env, monkeypatch, gate=L.CHECK_GATE)
    _, built, started = loop.tick()
    sha = built["sha"]
    assert started["record"]["gate"] == "check" and quick.launches == []
    runs.end(below)
    runs.end(sha)
    assert "advance" in _acts(loop.tick()) and env.main() == sha
    _git(env.o.origin, "update-ref", "refs/heads/main", main := env.o.change({"z.txt": "z\n"}))
    env.listed(main, {})
    assert _acts(loop.tick()) == ["slim"]
    runs.end(main, 2, "pytest", rows=(_row(NEW),))
    env.put(3, {"pkg/tests/test_z.py": "def test_z():\n    pass\n"})
    logged = loop.tick()
    assert _acts(logged) == ["slim", "build", "slim"] and env.main() == main
    assert logged[1]["members"] == [3] and logged[2]["record"]["gate"] == "check" and quick.launches == []
    assert not {"revert", "fallback"} & {r["action"] for r in env.lines()} and not env.posts
    assert not [r for r in env.lines() if re.search("quick tier|held: `main`", r.get("why") or "")]
