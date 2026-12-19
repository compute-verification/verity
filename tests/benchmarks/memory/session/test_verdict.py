"""`verdict.py`: the exit code and line of a served session's end, from the prover's and the verifier's records."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("poub_session_verdict", Path(__file__).resolve().parents[4] / "benchmarks" / "memory" / "session" / "verdict.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

ACCEPTED, REJECTED = {"accepted": True}, {"accepted": False, "failure": {"failure": "late", "t": 2},
                                           "windows_seen": [{"passes": 5}, {"passes": 6}, {"passes": 2}]}


@pytest.mark.parametrize("prover_rc, verifier, record, verifier_rc, code", [
    (0, {"sessions": [ACCEPTED]}, {"accepted": True}, 0, 0),
    (0, None, {"accepted": True}, 0, 0),                               # ROLE=prover: the verifier is not this run's
    (12, {"sessions": [REJECTED]}, {"accepted": False, "error": "late"}, 0, 6),
    (6, {"sessions": [REJECTED]}, {"accepted": False}, 0, 6),
    (0, {"sessions": [REJECTED]}, {"accepted": True}, 0, 6),          # whatever the prover says and exits with
    (12, None, {"accepted": False, "error": "ConnectionRefusedError"}, 0, 6),
    (12, {"sessions": [ACCEPTED]}, {"accepted": True}, 0, 12),        # a Commit that failed beside an accepted session
    (12, {}, None, 1, 12),                                             # and one that failed before any session
    (1, {}, None, 1, 1),
    (75, {}, None, 1, 75),
    (0, {}, {"accepted": True}, 0, 5),                                 # a green prover and no session on the verifier's record
    (0, {"refused": "the registry holds this store"}, {"accepted": True}, 3, 5),
    (0, {"sessions": [ACCEPTED]}, None, 0, 5),
    (0, None, None, 0, 5),
    (0, {"sessions": [ACCEPTED]}, {"accepted": True}, 1, 5),          # accepted on record beside a verifier that ended red
])
def test_the_verdict_ends_0_only_for_an_accepted_session_and_apart_for_a_rejected_one(
        prover_rc, verifier, record, verifier_rc, code):
    rc, line = V.verdict(prover_rc, verifier, record, 3000, verifier_rc)
    assert rc == code, line
    assert (rc == 0) == line.startswith("session accepted")


def test_a_rejected_sessions_line_says_why_and_what_a_pass_took():
    rc, line = V.verdict(12, {"sessions": [REJECTED]}, {"accepted": False, "error": "the run ended"}, 3000)
    assert rc == V.REJECTED == 6
    assert 'the verifier rejected it, {"failure": "late", "t": 2}' in line and "the prover's record: the run ended" in line
    assert "its passes came every 545 ms: state PASS_MS=545" in line   # 11 passes in the two windows that ended


def test_verdict_from_the_command_line_reads_the_records(tmp_path, capsys):
    (tmp_path / "verifier.json").write_text(json.dumps({"sessions": [ACCEPTED]}))
    (tmp_path / "prover.json").write_text(json.dumps({"sessions": [ACCEPTED]}))
    args = ["--out", str(tmp_path), "--record", str(tmp_path / "prover.json"), "--window-ms", "2000"]
    assert V.main([*args, "--prover-rc", "0", "--verifier-rc", "0"]) == 0
    assert capsys.readouterr().out == "remote session verdict: session accepted (1 on the verifier's record) (exit 0)\n"
    assert V.main([*args, "--prover-rc", "0", "--verifier-rc", "1"]) == V.VERIFIER_RED == 5
    (tmp_path / "verifier.json").write_text("{")                       # a record cut short is no record
    assert V.main([*args, "--prover-rc", "0", "--verifier-rc", "0"]) == 5
    assert V.main([*args, "--prover-rc", "0"]) == 0                # ROLE=prover: the prover's record alone
    assert "(exit 0)" in capsys.readouterr().out.splitlines()[-1]
