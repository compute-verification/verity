"""One honest run that remote's Lean verifier (``remote-v1``) accepts, every case made by a served run's programs.

* **Pearl+'s pass** is the pouw suite's `proved_pass` at the served size (k = 1,024 in 64 x 64 tiles, ``k_min`` 1,024,
  its salt coin a live session's), so its work is credited. W is Pearl+'s window record over it.
* **The window** is `test_audit_two_members`' two members, tied to W: its K = 128 proof block reads ``sw`` from a
  table W registers beside Pearl+'s own, and its docket is chained right after W. Both members are sampled
  (`RATE`), each proved by Flock's prover behind the outer prover and verified by the Lean verifier
  (``records_audit.py audit --tie W``).
* **Pearl+'s case** is its Python verdict held to W on a seeded sample session's coin, the Lean's
  (``pouw-pearlplus --tie W``) and ``served_passes.py case``.
* **The cases** are `served_cases.py`'s from the audit (SPOT's and the inference-only policy's, α and Γ read
  off the division) and Pearl+'s parts; `composite.py` composes them and runs ``remote-v1``.

The table is no row Pearl+ credits, the challenger is local and Pearl+'s sample is a test session's: the run shows
the path, and its size carries no guarantee.

About a quarter of an hour on four cores, so it stays out of every check but the nightly cold one, which runs it by
name with VERITY_SLOW=1 (check.py's `OPT_IN`), and runs wherever else VERITY_SLOW asks. Every other test of
``remote-v1`` hands it cases a test wrote (the composition difftest's, `test_composite`'s on a stub executable), and
every other test of a served run's program stops at that program's own verdict. Only here does each step read what
the step before it wrote, so only here does a break between them show: a docket the audit doesn't chain after W, a
registered read the Lean verifier refuses, a file a case's blobs don't list, a tie the composite holds two cases to."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

import verity_difftest as D
from verity.commitments import docket_digest as DD
from verity_difftest import settings as opt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PEARL_PLUS_PACKAGE = ROOT / "verity/protocols/accounting/compute/pouw/verifier/lean/pearlplus"
REMOTE_PACKAGE = ROOT / "verity/protocols/remote/verifier/lean"
H100 = "pearl-c-h100-v1-h3"
TABLE = "tied-table/0"
#: the rate that samples both members: a template is a stratum, and the table's reader is sampled like any proof block
RATE = "stratified-rate:1/1"
SAMPLED = 3
DEVELOPMENT = ("a smoke run on a CPU: a two-member window tied to Pearl+'s W by a table registered beside Pearl+'s "
               "own, the challenger local and Pearl+'s sample a seeded test session's")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]
OPT_IN = pytest.mark.skipif(opt.get("VERITY_SLOW") != "1",
                            reason="about a quarter of an hour on four cores: VERITY_SLOW=1")


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


A = _module("test_audit_two_members", HERE / "test_audit_two_members.py")
T = _module("test_pearl_c_vllm", ROOT / "tests" / "benchmarks" / "pouw" / "test_pearl_c_vllm.py")
SP = T.load("pearl_c_vllm_served_passes", T.POUW / "pearl_c_vllm" / "served_passes.py")
import composite as C  # noqa: E402  (beside a5, on the path `test_audit_two_members` put there)
import served_cases as SC  # noqa: E402

binaries = A.binaries


@OPT_IN
def test_remotes_lean_verifier_accepts_one_honest_run(tmp_path, binaries, capsys):
    passes = tmp_path / "pearl"
    path = T.proved_pass(passes / "pass-00000", H100, live=0, tile=(64, 64), k=1024, k_min=1024)[0]
    w = T.PWR.record([json.loads(path.read_text())])
    window = A._window(tmp_path / "window", own=TABLE, tie=w)
    (wfile := tmp_path / "w.json").write_text(json.dumps(w))
    assert json.loads((window / "registration.json").read_text())["previous"] == DD.digest(w)

    rc, row, audit, said = A._audit(tmp_path, window, binaries, "--deployed-key", "--tie", str(wfile), design=RATE)
    assert rc == 0 and row.get("ok") is True and row["draw"] == [0, 1], said

    shutil.copyfile(path.parent / "coins.json", passes / "coins.json")
    record, verify, lean = passes / "coin.json", passes / "verify.json", passes / "lean.json"
    r = T.VR.verify_passes([path], SAMPLED, 1, "test", T.VR.epoch_coins(passes / "coins.json"), None, window=w,
                           record=record, draw=T.challenger_sample())
    assert r["answer"]["verdict"] == "accept", r["line"]
    verify.write_text(json.dumps({"schema": SP.SCHEMA, "passes_dir": str(passes), "served_run": None, "class": None,
                                  "tie_record": str(wfile), "coin_record": str(record), **r}, default=str))
    p = subprocess.run([D.build(PEARL_PLUS_PACKAGE, "pouw-pearlplus"), "--coins", passes / "coins.json", "--draws",
                        str(SAMPLED), "--record", record, "--tie", wfile, path], capture_output=True, text=True)
    lean.write_text(p.stdout)
    got = json.loads(p.stdout)
    assert got["verdict"] == "accept" and got["work"]["credited"] > 0, (got, p.stderr[-2000:])
    assert SP.main(["case", "--passes", str(passes), "--verify", str(verify), "--lean", str(lean), "--out",
                    str(passes / "case")]) == 0

    capsys.readouterr()
    cases = tmp_path / "cases"
    assert SC.main(["--audit", str(audit), "--private", str(cases), "--from-division", "--pearlplus",
                    str(passes / "case")]) == 0
    made = [json.loads(x[5:]) for x in capsys.readouterr().out.splitlines() if x.startswith("CASE ")]
    want = dict.fromkeys((*C.COMPONENTS["remote-v1"], SC.V1), "accept")
    assert {c["protocol"]: c["verdict"] for c in made} == want, made

    assert C.main(["remote-v1", *(x for id in C.COMPONENTS["remote-v1"] for x in ("--cases", str(cases / SC.DIRS[id]))),
                   "--private-out", str(tmp_path / "private"), "--public-out", str(tmp_path / "public"),
                   "--exe", str(D.build(REMOTE_PACKAGE, "remote-v1")), "--development", DEVELOPMENT]) == 0
    lines = (tmp_path / "public" / "verdicts.txt").read_text().splitlines()
    assert f"VERDICT {C.PRODUCTS['remote-v1']} accept" in lines, lines
    assert [x for x in lines if x.startswith("PIECE ")] == [f"PIECE {id} accept" for id in C.COMPONENTS["remote-v1"]]
    assert not [x for x in lines if x.startswith("NOT_COVERED ")], lines
