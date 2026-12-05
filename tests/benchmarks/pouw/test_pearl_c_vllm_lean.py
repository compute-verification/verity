"""``served_passes.py lean``, the served Pearl+ flow's Lean step, against a stand-in ``pouw-pearlplus`` (a shell script that
records its command line and prints what a test gives it) over a served run ``verify`` judged: two honest passes of one
epoch (`test_pearl_c_vllm.proved_pass`) in a serve dir, verified at 3 samples on this node's coins, which are fixed.

The step runs the executable on the passes that run's document names, the epoch's coins, its sample count, its coin
record, the W ``verify --tie`` held the passes to and, on a live session's coins, ``--of-record`` (`lean_argv`), and
writes the Lean's answer, W at ``tie``, whatever the Python's verdict says: where the printout differs from the Python's on
a field the Lean's difftest holds (`LEAN_HELD`), its ``drawn`` or its W, the check document names the fields, and the
answer is still the Lean's. No verdict (an exit code that isn't its verdict's, a printout that isn't one, no coin record,
passes other than those the coin was drawn on, no executable) writes none and removes one there, and both verdicts go
to the check document either way. The real executable's run is `benchmarks/one_stage`'s ``test_served_pearlplus_lean``.

``served_passes.py case`` on the Lean answer written there writes the run's case's parts for remote's composite of record
(`verity/pouw/pearl-plus/v1`): its params, the retained manifests, the window record W the verdict held the passes to,
the evidence of each file the Lean's opened tiles read and those files' bytes once each, private; it writes none without
a Lean answer or a coin record, on passes the verdict didn't read, on a Lean answer over another source, or on a
verdict that held the passes to no W or to another than its file holds.

``verify.sh``, the kernel window's verify job, runs the step on each of the window's passes and exits on the Lean's
verdicts alone."""
from __future__ import annotations

import hashlib
import json
import socket
import stat
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import test_pearl_c_vllm as T  # the served passes' test: its honest passes, their serve dir and its `verify`
from conftest import load
from verity.commitments import domains as DM

SP = load("pearl_c_vllm/served_passes.py")
H100 = "pearl-c-h100-v1-h3"
SOURCE = b"verifier" * 4
W = "d7" * 64
#: the clock the fixture's ``verify`` ran on (`served_passes.CLOCK`'s two readings) and this host as `check_cost` names it
VERIFY_CLOCK, NODE = (100.0, 107.5), socket.gethostname().split(".")[0]
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tuple[Path, Path, dict]:
    """The serve dir, ``verify``'s document's path and the document, accepted."""
    from verity.protocols.accounting.compute.pouw.verifier import verifier as PV

    tmp = tmp_path_factory.mktemp("lean")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(PV, "coins", lambda n: SOURCE[:n])
        # `served_verify` runs the module under this name now, another object than `SP` once a test file loaded it again
        mp.setattr(sys.modules[SP.__name__], "CLOCK", iter(VERIFY_CLOCK).__next__)
        for k in ("PEARLC_CHALLENGER_GATE", "PEARLC_CHALLENGER_PEER"):
            mp.delenv(k, raising=False)
        a, b = (T.proved_pass(tmp / name, H100, s)[0] for name, s in (("a", 0), ("b", 1)))
        d = T._serve_dir(tmp, [a, b])
        rc, doc, _answer = T.served_verify(d, tmp / "piece" / "verify.json")
    assert rc == 0 and doc["answer"]["verdict"] == "accept" and doc["source"] == SOURCE.hex(), doc["line"]
    return d, tmp / "piece" / "verify.json", doc


def stub(tmp_path: Path, said: dict | str, rc: int) -> Path:
    """A ``pouw-pearlplus`` that writes its arguments to ``argv`` beside it, prints `said` and exits `rc`."""
    (tmp_path / "said").write_text(said if isinstance(said, str) else json.dumps(said) + "\n")
    exe = tmp_path / "pouw-pearlplus"
    exe.write_text('#!/bin/sh\nd=$(dirname "$0")\nprintf \'%s\\n\' "$@" > "$d/argv"\ncat "$d/said"\nexit ' + str(rc) + "\n")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


def printout(doc: dict, **kw) -> dict:
    """The Lean's printout where it is the Python's verdict `doc`, with `kw` over it."""
    return {**SP.python_answer(doc), "drawn": doc["draws"], **kw}


def lean(tmp_path: Path, verify: Path, d: Path, exe: Path, *more: str) -> tuple[int, dict | None, dict]:
    out = tmp_path / "piece" / "pearlplus-lean.json"
    rc = SP.main(["lean", "--passes", str(d), "--verify", str(verify), "--exe", str(exe), "--out", str(out), *more])
    check = json.loads((out.with_name(SP.LEAN_CHECK)).read_text())
    return rc, json.loads(out.read_text()) if out.exists() else None, check


def test_an_agreeing_lean_verdict_is_written_where_the_compose_reads_it_with_both_verdicts_and_its_command_line(run, tmp_path):
    """The step runs the executable on the run's passes in order, the epoch's coins, the sample count and the coin record
    verify wrote, and writes the Lean's printout as its answer; the check document holds both verdicts, the command
    line and the executable's SHA-256."""
    d, verify, doc = run
    got = printout(doc)
    exe = stub(tmp_path, got, 0)
    rc, answer, check = lean(tmp_path, verify, d, exe)
    passes = [Path(p["manifest"]) for p in json.loads((d / "served.json").read_text())["passes"]]
    argv = [str(exe), "--coins", str(d / "coins.json"), "--draws", "3", "--record", str(d / SP.COIN), "--over-cap",
            doc["over_cap"], "--test-instance", *map(str, passes)]
    assert rc == 0 and answer == {**got, "tie": None}
    assert (tmp_path / "argv").read_text().splitlines() == argv[1:] and check["argv"] == argv
    assert (check["reason"], check["differ"], check["lean"], check["python"]) == (None, [], got, SP.python_answer(doc))
    assert check["exe_sha256"] == hashlib.sha256(exe.read_bytes()).hexdigest() and check["rc"] == 0
    assert answer["work"] == doc["answer"]["public"]["work"] and answer["source"] == SOURCE.hex()


def test_each_check_records_its_wall_seconds_and_the_node_it_ran_on(run, tmp_path, monkeypatch):
    """``verify``'s document and ``lean``'s check document each hold what their check cost (`check_cost`): its wall
    seconds on the step's clock and this host's name, the Python check's beside its processes. An executable that gives no
    verdict still cost what it ran, and a step that refuses before the executable runs records none."""
    d, verify, doc = run
    assert doc["check_cost"] == {"seconds": 7.5, "node": NODE, "jobs": 1}
    monkeypatch.setattr(SP, "CLOCK", iter((10.0, 13.25, 20.0, 20.5)).__next__)
    rc, _answer, check = lean(tmp_path, verify, d, stub(tmp_path, printout(doc), 0))
    assert rc == 0 and check["check_cost"] == {"seconds": 3.25, "node": NODE}
    rc, _answer, check = lean(tmp_path, verify, d, stub(tmp_path, "lake: no such target\n", 1))
    assert rc == 2 and check["check_cost"] == {"seconds": 0.5, "node": NODE}
    rc, _answer, check = lean(tmp_path, verify, d, tmp_path / "none")
    assert rc == 2 and check["check_cost"] is None


def test_a_lean_verdict_that_differs_from_the_pythons_on_any_held_field_is_still_the_answer(run, tmp_path):
    """Each field the difftest holds, ``drawn`` and the W the Lean names: one differing from the Python's still writes the
    Lean's printout as the answer, with the Lean's exit, and the check document names the fields beside both verdicts.
    The Python's verdict is a measurement: nothing it says removes or replaces the Lean's."""
    d, verify, doc = run
    work = doc["answer"]["public"]["work"]
    cases = [({"work": {**work, "credited": work["credited"] + 1}}, ["work"]),
             ({"source": "00" * 32}, ["source"]),
             ({"commitment": "00" * 64, "verdicts": []}, ["commitment", "verdicts"]),
             ({"drawn": 4}, ["drawn"]),
             ({"public": {"tie": "ab" * 64}}, ["tie"]),
             ({"verdict": "reject", "reason": "pass 0 tile 3: B opening", "work": None}, ["verdict", "reason", "work"])]
    for kw, differ in cases:
        said = printout(doc, **kw)
        rc, answer, check = lean(tmp_path, verify, d, stub(tmp_path, said, int(said["verdict"] != "accept")))
        assert (rc, check["differ"], check["reason"]) == (int(said["verdict"] != "accept"), differ, None), kw
        assert answer == check["answer"] == SP.lean_answer(said) and check["python"] == SP.python_answer(doc)
        assert "the Python's differs in " + ", ".join(differ) in check["line"]


def test_the_lean_verdicts_w_is_the_answers_tie_whatever_the_pythons(run, tmp_path):
    """A Lean that names W (as ``public.tie`` or ``tie``, a digest or ``{"record": digest}``) carries it at ``tie.record``
    in its answer, where the compose reads it; a W other than the Python's verdict's, or none where it names one, is
    still the answer's, and the check names ``tie`` among the fields that differ."""
    d, verify, doc = run
    tied = {**doc, "tie": {"record": W, "tables": 8}}
    (v := tmp_path / "verify.json").write_text(json.dumps(tied))
    for kw in ({"public": {"tie": W}}, {"tie": W}, {"tie": {"record": W}}):
        rc, answer, _ = lean(tmp_path, v, d, stub(tmp_path, printout(doc, **kw), 0))
        assert rc == 0 and answer["tie"]["record"] == W, kw
    rc, answer, check = lean(tmp_path, verify, d, stub(tmp_path, printout(doc, tie=W), 0))
    assert (rc, answer["tie"], check["differ"]) == (0, {"record": W}, ["tie"])
    rc, answer, check = lean(tmp_path, v, d, stub(tmp_path, printout(doc), 0))
    assert (rc, answer["tie"], check["differ"]) == (0, None, ["tie"])


def test_the_lean_is_given_w_and_on_live_coins_is_asked_for_a_verdict_of_record(run, tmp_path):
    """The W ``verify --tie`` named goes to the Lean as ``--tie W``, and a run on a live session's coins (``coins.json`` of
    `window.LIVE_SCHEME`) adds ``--of-record``; both after the rule on a tile over its inert-work bound and the test
    instance and before the passes, which stay last."""
    import shutil
    from verity.protocols.accounting.compute.pouw.verifier import window as Wd
    from verity.protocols.proof.spot.verifier.challenger import challenger as Ch

    d, verify, doc = run
    (wfile := tmp_path / "w.json").write_text("{}")
    (v := tmp_path / "verify.json").write_text(json.dumps({**doc, "tie_record": str(wfile), "tie": {"record": W}}))
    exe = stub(tmp_path, printout(doc, tie={"record": W, "tables": 8}), 0)
    passes = [str(Path(p["manifest"])) for p in json.loads((d / "served.json").read_text())["passes"]]
    rc, _answer, check = lean(tmp_path, v, d, exe)
    head = [str(exe), "--coins", str(d / "coins.json"), "--draws", "3", "--record", str(d / SP.COIN), "--over-cap",
            doc["over_cap"], "--test-instance"]
    assert rc == 0 and check["argv"] == [*head, "--tie", str(wfile), *passes]
    (live := tmp_path / "live").mkdir()
    shutil.copytree(d, live, dirs_exist_ok=True)
    coins = Ch.LiveChallenger(Wd.LIVE_SCHEME, 0, Wd.SALT_FAMILIES, lambda n: b"\x01" * n).commitment
    (live / "coins.json").write_text(json.dumps(coins.to_json()))
    rc, _answer, check = lean(tmp_path, v, live, exe)
    head = [str(exe), "--coins", str(live / "coins.json"), "--draws", "3", "--record", str(d / SP.COIN), "--over-cap",
            doc["over_cap"], "--test-instance"]
    assert check["argv"] == [*head, "--tie", str(wfile), "--of-record", *passes]


def test_an_agreeing_rejection_is_written_and_the_lean_exit_code_must_be_its_verdicts(run, tmp_path):
    """A rejection both give is written (exit 1), for the compose to name; a printout whose exit code isn't its verdict's,
    or that isn't one JSON object, is no verdict."""
    d, verify, doc = run
    no = {**doc, "answer": {**doc["answer"], "verdict": "reject", "reason": "pass 0 tile 3: B opening", "public": None}}
    (v := tmp_path / "verify.json").write_text(json.dumps(no))
    rc, answer, _ = lean(tmp_path, v, d, stub(tmp_path, printout(no), 1))
    assert rc == 1 and (answer["verdict"], answer["reason"], answer["work"]) == ("reject", "pass 0 tile 3: B opening", None)
    for said, code in ((printout(no), 0), (printout(doc), 1), ("lake: no such target\n", 1), ("[1, 2]\n", 0), ("", 0)):
        rc, answer, check = lean(tmp_path, verify, d, stub(tmp_path, said, code))
        assert (rc, answer, check["lean"]) == (2, None, None) and check["reason"].startswith(f"the Lean exited {code}")


@pytest.mark.parametrize("said", ["PANIC at PouwVerifier.PearlPlus.run M:1:2: boom", "Error: index out of bounds"])
def test_a_lean_that_panics_beside_an_agreeing_accept_with_exit_0_is_refused_by_name(run, tmp_path, said):
    """A ``pouw-pearlplus`` that writes a panic line (a ``PANIC`` one, or an out-of-range index's with none) and prints the
    Python's own accept with exit 0 gives no answer: the step runs it under `lean_child` and refuses it by
    `lean_child.LEAN_PANIC`, whatever it printed."""
    from verity.protocols.proof.spot.verifier.one_stage import lean_child as LC

    d, verify, doc = run
    exe = stub(tmp_path, printout(doc), 0)
    exe.write_text(exe.read_text().replace("cat ", f"echo '{said}' >&2\ncat ", 1))
    rc, answer, check = lean(tmp_path, verify, d, exe)
    assert (rc, answer) == (2, None) and check["reason"] == f"{LC.LEAN_PANIC}: {said}", check["reason"]


@pytest.mark.parametrize("end, how", [("kill -ABRT $$", "killed by SIGABRT"), ("exit 3", "status 3"),
                                      ("exit 134", "status 134 (abort)")])
def test_a_lean_killed_by_a_signal_or_with_no_verdicts_exit_status_is_refused_by_name(run, tmp_path, end, how):
    """A ``pouw-pearlplus`` that prints the Python's own accept, then ends by a signal or with a status that is no
    verdict's (`served_passes.PEARLPLUS_EXITS`: 0 accept, 1 reject; 134 an abort's) gives no answer:
    `lean_child.LEAN_EXIT`, whatever it printed."""
    from verity.protocols.proof.spot.verifier.one_stage import lean_child as LC

    d, verify, doc = run
    exe = stub(tmp_path, printout(doc), 0)
    exe.write_text(exe.read_text().replace("exit 0\n", f"{end}\n"))
    rc, answer, check = lean(tmp_path, verify, d, exe)
    assert (rc, answer) == (2, None) and check["reason"] == f"{LC.LEAN_EXIT}: {how}", check["reason"]


def test_the_step_refuses_before_the_lean_without_a_coin_record_the_verdicts_passes_or_an_executable(run, tmp_path):
    """No coin record (nothing pins the Lean's source to the Python's), passes other than those the verdict read (a pass's
    manifest changed since), or no executable: no answer, and the executable never runs."""
    d, verify, doc = run
    exe = stub(tmp_path, printout(doc), 0)
    (v := tmp_path / "verify.json").write_text(json.dumps({**doc, "coin_record": None}))
    rc, answer, check = lean(tmp_path, v, d, exe)
    assert (rc, answer, check["argv"]) == (2, None, None) and "recorded no coin" in check["reason"]
    (v := tmp_path / "verify.json").write_text(json.dumps({**doc, "passes": doc["passes"][:1]}))
    rc, answer, check = lean(tmp_path, v, d, exe)
    assert (rc, answer) == (2, None) and "not the ones the Python verdict read" in check["reason"]
    rc, answer, check = lean(tmp_path, verify, d, tmp_path / "none")
    assert (rc, answer) == (2, None) and check["reason"] == f"no Lean executable at {tmp_path / 'none'}"
    assert not (tmp_path / "argv").exists()


def case(d: Path, verify: Path, answer: Path, out: Path) -> int:
    return SP.main(["case", "--passes", str(d), "--verify", str(verify), "--lean", str(answer), "--out", str(out)])


def tied(run, tmp_path: Path) -> tuple[Path, dict, dict]:
    """`run`'s verdict as ``verify --tie`` leaves it once it held the passes to a window record W: its document's path,
    the document, naming W's file and its digest, and W; with the Lean's agreeing answer written beside it."""
    from verity.commitments import docket_digest as DD

    d, _verify, doc = run
    w = {"format": DM.REGISTRATION, "protocol": DM.ONE_STAGE_PROTOCOL, "window": {"version": 2}, "registered": [], "previous": None}
    (wfile := tmp_path / "w.json").write_text(json.dumps(w))
    held = {**doc, "tie_record": str(wfile), "tie": {"record": DD.digest(w), "tables": 0}}
    (v := tmp_path / "tied.json").write_text(json.dumps(held))
    assert lean(tmp_path, v, d, stub(tmp_path, printout(doc, tie=held["tie"]), 0))[0] == 0
    return v, held, w


def test_case_writes_the_runs_case_parts_and_each_file_its_opened_tiles_read_privately(run, tmp_path, capsys):
    """The params are the epoch's coins, the sample count and the coin record's four fields the protocol's params name,
    its source this run's; the manifests the retained passes' in order; the window the record W the verdict held
    the passes to, with the coin record's rounds and dropped rounds; the evidence, per pass, each file the Lean's
    opened tiles read (`tile_files`, sampled and exclusion tiles alike) under the SHA-512 of its bytes, and the blobs
    exactly those files, each once, 0700 with files 0600."""
    d, _, doc = run
    verify, _, w = tied(run, tmp_path)
    answer, out = tmp_path / "piece" / "pearlplus-lean.json", tmp_path / "case"
    capsys.readouterr()
    assert case(d, verify, answer, out) == 0
    assert capsys.readouterr().out.startswith("case accept: 2 passes, ")
    parts, coin = json.loads((out / SP.CASE_PARTS).read_text()), json.loads((d / SP.COIN).read_text())
    paths = [Path(p["manifest"]) for p in json.loads((d / "served.json").read_text())["passes"]]
    assert (parts["schema"], parts["delta"]) == (SP.CASE_SCHEMA, doc["delta"])
    assert parts["params"] == {"coins": json.loads((d / "coins.json").read_text()), "draws": 3,
                               "record": {**{k: coin[k] for k in SP.CASE_RECORD}, "source": SOURCE.hex()}}
    assert sorted(parts["params"]["record"]) == ["commitment", "draw", "schema", "source"]
    assert parts["manifests"] == [json.loads(p.read_text()) for p in paths]
    assert parts["window"] == {"dropped": coin["dropped"], "record": w, "rounds": coin["rounds"]}
    assert (coin["rounds"], coin["dropped"]) == ([0, 1], [])
    assert parts["lean"] == {"verdict": "accept", "reason": None, "drawn": 3, "work": doc["answer"]["public"]["work"],
                             "exact_work": None}
    coins = T.VR.epoch_coins(d / "coins.json")
    passes, want = [T.VR.load(p, coins) for p in paths], [{} for _ in paths]
    for v in doc["verdicts"]:
        for spec in SP.tile_files(passes[v["pass"]], v["tile"]):
            data = (paths[v["pass"]].parent / spec["path"]).read_bytes()
            want[v["pass"]][spec["path"]] = hashlib.sha512(data).hexdigest()
    assert parts["evidence"] == {"files": want} and all(want)
    blobs = out / SP.CASE_BLOBS
    assert sorted(f.name for f in blobs.iterdir()) == sorted({h for f in want for h in f.values()})
    assert all(hashlib.sha512(f.read_bytes()).hexdigest() == f.name for f in blobs.iterdir())
    assert stat.S_IMODE(out.stat().st_mode) == stat.S_IMODE(blobs.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(f.stat().st_mode) == 0o600 for f in out.rglob("*") if f.is_file())


def test_the_cases_blobs_alone_open_each_tile_the_verdict_opened(run, tmp_path):
    """The composite's Pearl+ check reads the case's blobs and nothing else: laid out by the paths the evidence names,
    they give the prover's opening of every opened tile, and of its call's y, as the pass's own files do."""
    d, _, doc = run
    verify, _, _ = tied(run, tmp_path)
    out = tmp_path / "case"
    assert case(d, verify, tmp_path / "piece" / "pearlplus-lean.json", out) == 0
    files = json.loads((out / SP.CASE_PARTS).read_text())["evidence"]["files"]
    coins = T.VR.epoch_coins(d / "coins.json")
    passes = [T.VR.load(Path(p["manifest"]), coins) for p in json.loads((d / "served.json").read_text())["passes"]]
    for i, held in enumerate(files):
        for path, h in held.items():
            (f := tmp_path / "blobs-only" / str(i) / path).parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes((out / SP.CASE_BLOBS / h).read_bytes())
    assert doc["verdicts"]
    for v in doc["verdicts"]:
        p, tile = passes[v["pass"]], v["tile"]
        alone = T.VR.prover_of(p.man, tmp_path / "blobs-only" / str(v["pass"]), p.verifier.refs)
        assert alone.open(p.epoch, tile) == p.prover.open(p.epoch, tile)
        if "y" in p.man["matmuls"][p.verifier.refs[tile].matmul]:
            assert alone.open_y(p.epoch, tile) == p.prover.open_y(p.epoch, tile)


def test_case_writes_nothing_without_the_lean_answer_its_coin_record_or_its_passes_or_on_another_source(run, tmp_path):
    """Nor without the window record W the verdict held the passes to: a verdict tied to none, one whose W's file is
    gone, and one whose file holds another record than the verdict names."""
    d, untied, _ = run
    verify, doc, w = tied(run, tmp_path)
    answer = tmp_path / "piece" / "pearlplus-lean.json"
    (other := tmp_path / "other.json").write_text(json.dumps({**json.loads(answer.read_text()), "source": "00" * 32}))
    (no_coin := tmp_path / "no-coin.json").write_text(json.dumps({**doc, "coin_record": None}))
    (fewer := tmp_path / "fewer.json").write_text(json.dumps({**doc, "passes": doc["passes"][:1]}))
    (gone := tmp_path / "gone.json").write_text(json.dumps({**doc, "tie_record": str(tmp_path / "no-w.json")}))
    (tmp_path / "w2.json").write_text(json.dumps({**w, "registered": [{"value": "x"}]}))
    (swapped := tmp_path / "swapped.json").write_text(json.dumps({**doc, "tie_record": str(tmp_path / "w2.json")}))
    for n, (v, a) in enumerate(((verify, tmp_path / "none.json"), (no_coin, answer), (fewer, answer), (verify, other),
                                (untied, answer), (gone, answer), (swapped, answer))):
        assert case(d, v, a, tmp_path / f"case{n}") == 2, n
        assert not (tmp_path / f"case{n}").exists(), n


def test_verify_sh_exits_on_the_leans_verdict_on_each_pass(tmp_path, monkeypatch):
    """``verify.sh`` on a window's passes (an honest prefill and decode, each `test_pearl_c_vllm.proved_pass`'s, of one epoch, each round 0 of a device run of its own as verified alone, as a test instance, ``TEST_INSTANCE=1``), their coin records drawn
    first on a fixed source, which the script's twin reads as a retry does, and a ``pouw-pearlplus`` that gives each pass
    the twin's verdict but those ``REFUSE`` names, where it answers nothing: the script exits 0 where the Lean accepts
    prefill and decode, and 1 where the Lean answers nothing on the prefill, which the twin accepts. `panel_rows.verdicts`
    reads the Lean's verdicts it leaves."""
    import os
    import subprocess

    from verity.protocols.accounting.compute.pouw.verifier import verifier as PV

    monkeypatch.setattr(PV, "coins", lambda n: SOURCE[:n])
    for k in ("PEARLC_CHALLENGER_GATE", "PEARLC_CHALLENGER_PEER"):
        monkeypatch.delenv(k, raising=False)
    run, passes, said = "r-window", tmp_path / "work" / "passes" / "r-window", tmp_path / "said"
    said.mkdir()
    for name in ("prefill", "decode"):
        T.proved_pass(passes / name, H100)
    (passes / "coins.json").write_text((passes / "prefill" / "coins.json").read_text())
    for name, rc in (("prefill", 0), ("decode", 0)):
        d = passes / name
        got = SP.main(["verify", "--passes", str(passes), "--manifest", str(d / "manifest.json"), "--coin-record",
                       str(d / "coin.json"), "--out", str(said / f"{name}-verify.json"), "--draws", "3", "--jobs", "1",
                       "--test-instance"])
        assert got == rc, name
        (said / f"{name}.json").write_text(json.dumps(printout(json.loads((said / f"{name}-verify.json").read_text()))))
        (said / f"{name}.rc").write_text(str(rc))
    exe = tmp_path / "pouw-pearlplus"
    exe.write_text(f'#!/bin/sh\nfor a; do last=$a; done\nd=$(basename "$(dirname "$last")")\n'
                   f'case " $REFUSE " in *" $d "*) exit 2;; esac\ncat "{said}/$d.json"\nexit $(cat "{said}/$d.rc")\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    (venv := tmp_path / "venv" / "bin").mkdir(parents=True)
    (venv / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (venv / "python").chmod(0o755)
    PR = T.load("pearl_c_vllm_panel_rows", T.POUW / "pearl_c_vllm" / "panel_rows.py")

    def verify_sh(out: Path, refuse: str) -> subprocess.CompletedProcess:
        out.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith("PEARLC_CHALLENGER_")}
        env |= {"WORK": str(tmp_path / "work"), "VERITY_BENCH_VENV": str(venv.parent), "PEARLPLUS_LEAN_EXE": str(exe),
                "TEST_INSTANCE": "1", "OUT": str(out), "REFUSE": refuse}
        return subprocess.run(["bash", str(T.POUW / "pearl_c_vllm" / "verify.sh"), run, "1"], cwd=T.POUW.parents[1],
                              env=env, capture_output=True, text=True)

    r = verify_sh(tmp_path / "out", "")
    assert r.returncode == 0, r.stdout + r.stderr
    assert [ln for ln in r.stdout.splitlines() if ln.startswith("verify.sh: ")] == [
        "verify.sh: prefill: the Lean's ACCEPT, as a prefill pass must have",
        "verify.sh: decode: the Lean's ACCEPT, as a decode pass must have"]
    v = PR.verdicts(tmp_path / "out")
    assert {p: x["accepted"] for p, x in v.items()} == {"prefill": True, "decode": True}
    assert v["prefill"]["line"].startswith("ACCEPT ")
    assert all(x["transcript"] in x["line"] for x in v.values())
    r = verify_sh(tmp_path / "out-prefill", "prefill")
    assert r.returncode == 1, r.stdout + r.stderr
    assert "verify.sh: prefill: the Lean's exit 2, where a prefill pass must have its ACCEPT (exit 0)" in r.stdout
    v = PR.verdicts(tmp_path / "out-prefill")
    assert v["prefill"]["accepted"] is None and v["prefill"]["line"].startswith("lean REFUSED: ")
    assert not (tmp_path / "out-prefill" / "prefill-lean.json").exists()
