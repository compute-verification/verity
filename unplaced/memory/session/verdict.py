"""How a served session ended, in one line, and the exit code that says it (`verdict`), for `run.sh`'s SERVE=node: from
the prover's exit code, OUT/verifier.json and the verifier's exit code (with --verifier-rc: `run.sh` ran the verifier
too) and the prover's record of the session (`node.py`'s prover.json).

    python verdict.py --out OUT --prover-rc RC [--verifier-rc RC] [--record JSON] [--window-ms MS]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

VERIFIER_RED, REJECTED = 5, 6
"""`run.sh`'s exit codes that this file decides: a prover that ended 0 with no accepted session on record, and a session
that was not accepted."""


def pass_ms_seen(session: dict, window_ms: int) -> int | None:
    """The milliseconds a pass took in a verifier's ``session`` record, from its windows that ended with another
    after them (the last one seen may have been cut short); None when it saw none."""
    full = [w.get("passes") for w in (session.get("windows_seen") or [])[:-1]]
    full = [p for p in full if type(p) is int and p > 0]
    return round(window_ms * len(full) / sum(full)) if full else None


def verdict(prover_rc: int, verifier: dict | None, record: dict | None, window_ms: int | None = None,
            verifier_rc: int = 0) -> tuple[int, str]:
    """(`run.sh`'s exit code, the line that says why) of a served session: ``prover_rc`` the prover's exit code,
    ``verifier`` the verifier's record where `run.sh` ran it too (verifier.json; {} when it left none) and
    ``verifier_rc`` its exit code, ``record`` the prover's record of its session (``accepted``, and ``error`` or
    ``failure``), None when it left none.  0 only when every side that has a record accepted; `REJECTED` when either
    says not accepted (the verifier rejected the session, or it failed where the prover's record says), whatever the
    prover's code, so a session that was not accepted and a Commit that failed beside it end apart; else the
    prover's code when it is not 0; else `VERIFIER_RED`: a prover that ended 0 with no accepted session on record, or
    beside a verifier that ended red."""
    sessions = (verifier or {}).get("sessions") or []
    said = [s.get("accepted") for s in sessions]
    mine = None if record is None else record.get("accepted")
    if False in said or mine is False:
        s = next((s for s in sessions if s.get("accepted") is False), None)
        why = [] if s is None else ["the verifier rejected it" + (f", {json.dumps(s['failure'])}" if s.get("failure") else "")]
        if mine is False:
            said_why = [str(record[k]) for k in ("error", "failure") if record.get(k)]
            why.append("the prover's record: " + ("; ".join(said_why) if said_why else "not accepted"))
        seen = pass_ms_seen(s or (sessions[0] if sessions else {}), window_ms) if window_ms else None
        if seen:
            why.append(f"its passes came every {seen} ms: state PASS_MS={seen}")
        return REJECTED, "session not accepted: " + "; ".join(why)
    if prover_rc != 0:
        return prover_rc, (f"the prover ended {prover_rc} with "
                           + ("its session accepted" if mine is True else "no session on record"))
    if verifier is not None and not (said and all(a is True for a in said)):
        return VERIFIER_RED, ("the prover ended 0 and the verifier left no accepted session on record"
                              + (f": it refused the registration, {verifier['refused']}" if verifier.get("refused") else ""))
    if mine is not True:
        return VERIFIER_RED, "the prover ended 0 and left no record of an accepted session"
    if verifier_rc != 0:
        return VERIFIER_RED, f"the session is accepted on record and the verifier ended {verifier_rc}"
    return 0, "session accepted" + (f" ({len(said)} on the verifier's record)" if said else "")


def read_json(path: Path) -> dict | None:
    """The JSON object in ``path``; None where no file is, and, said on stdout, where what is there can't be read as
    one (a record cut short), which a verdict takes as no record."""
    if not Path(path).is_file():
        return None
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        print(f"verdict: {path} holds no record ({type(e).__name__}: {e})", flush=True)
        return None
    return doc if isinstance(doc, dict) else None


def node_record(doc: dict) -> dict:
    """A whole-node prover's record (`node.py`'s prover.json, a session a plan word) as one session's: accepted only
    when it has sessions and each was, else the first one that wasn't, or the error it ended on."""
    sessions = doc["sessions"]
    out = {k: doc[k] for k in ("error",) if doc.get(k)}
    if (bad := next((s for s in sessions if s.get("accepted") is not True), None)) is not None:
        return {**out, "accepted": False, "failure": bad.get("failure")}
    return {**out, "accepted": True} if sessions and not out else out


def verdict_main(a: argparse.Namespace) -> int:
    record = read_json(a.record) if a.record else None
    if record is not None and isinstance(record.get("sessions"), list) and "accepted" not in record:
        record = node_record(record)
    both = a.verifier_rc is not None
    rc, line = verdict(a.prover_rc, (read_json(a.out / "verifier.json") or {}) if both else None, record,
                       a.window_ms, a.verifier_rc or 0)
    print(f"remote session verdict: {line} (exit {rc})", flush=True)
    return rc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="the run's out/")
    ap.add_argument("--prover-rc", type=int, required=True, help="the prover's exit code")
    ap.add_argument("--verifier-rc", type=int,
                    help="the exit code of the verifier this run started, whose record is OUT/verifier.json")
    ap.add_argument("--record", type=Path, help="the prover's record of its session")
    ap.add_argument("--window-ms", type=int, help="the windows the verifier ran, to say what a pass took in a rejected "
                                                  "session")
    return verdict_main(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
