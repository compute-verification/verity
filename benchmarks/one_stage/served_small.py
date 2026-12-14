"""The vLLM adapter's own served window at the smallest class whose every unit Flock proves, through the one-stage audit
(`records_audit.py audit`, as `two_members.audit` runs it) in each of two forms of the same circuit: as lowered, and with
its run inputs (`interface.Circuit`'s ``run_inputs``), each input port nothing else fills read from its run input node.

    python benchmarks/one_stage/served_small.py --out DIR [--form FORM] [--stage-workers N]

It prints one JSON line: for each form, whether its window was written, the audit's exit code, and its verdict or the
refusal's text. Where this machine lacks the audit's binaries (`two_members.binaries`) it writes both windows, runs no
audit and exits `NOT_RUN`. Staging is where the audit's time before the sample goes, so it places each class's unit with a
compiled `flock-tmpl-unit` (`two_members.tmpl_unit_exe`) and stages `STAGE_WORKERS` members at once."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import two_members as TM  # noqa: E402

#: the run root both forms are committed under
RUN = TM.RUN
#: one proof block of every stratum at this window's size
RULE = "stratified-rate:1/4096"
#: units a member
MEMBER_UNITS = 64
#: each form, by name: whether its circuit reads its run inputs
FORMS = {"lowered": False, "run-inputs": True}
#: the exit where the audit's binaries are not on this machine
NOT_RUN = 3
#: door stagings at once (the audit's ``--stage-workers``, which it holds to what the machine's CPUs and memory allow)
STAGE_WORKERS = os.cpu_count() or 1
#: Lean checks of finished members at once (the audit's ``--lean-workers``)
LEAN_WORKERS = 4


def lanes(cls: Any) -> list[tuple[int, int, int, list[int]]]:
    """Bucket 0's lanes of ``cls``: one request in lane 0, a prompt of one id and one output, every other lane empty.
    One request is the fewest a served window has, and its one position's layers already put a template's units in
    several ranges of C's root."""
    p = cls.prompt
    return [(1, 1, 1, [17] + [0] * (p - 1)), *[(0, 0, 0, [0] * p)] * (cls.lanes - 1)]


def build(at: tuple[Any, Any, Any] | None = None) -> tuple[Any, Any]:
    """The served window of `lanes` with no engine (the vLLM suite's `test_window_rows.served_window`), every node
    computed, at ``at``, (model config, class, grain), `test_window_circuit`'s ``PROVABLE`` unless given -> it and its
    class."""
    adapter = str(ROOT / "tests" / "adapters" / "vllm")
    if adapter not in sys.path:
        sys.path.insert(0, adapter)
    from tests.program.predict import test_window_circuit as TC
    from tests.program.predict import test_window_rows as TW

    config, cls, grain = at if at is not None else (TC.PROVABLE, TC.PROVABLE_CLASS, TC.PROVABLE_GRAIN)
    return TW.served_window(lanes(cls), config, cls, grain), cls


def write(d: Path, built: tuple[Any, Any], run_inputs: bool, rule: str = RULE, previous: str | None = None) -> int:
    """The window written to ``d / "window"`` by the adapter's own `window_record.commit`, as `prove_path.py
    window-commit` writes one (no advice; its scan state a stand-in, the window's own value under its run root), in the
    run-inputs form or as lowered, under the design ``rule`` names
    over it, its docket chained right after the record of digest ``previous`` where one is given, and the weights'
    registered entries the verifier pins before the run, ``d / "registered.json"`` (the audit's ``--registered``) ->
    its members."""
    from verity.circuits.codec import program_digest
    from verity.protocols.run import schemes
    from verity_vllm.program.predict import scan_state as SS
    from verity_vllm.program.predict import window_record as WREC
    from verity_vllm.program.predict import window_rows as WR

    SR = schemes.catalog("network-attester", "scan_state_rows")
    w, cls = built
    low = dataclasses.replace(w.low, circuit=dataclasses.replace(w.low.circuit, run_inputs=True)) if run_inputs else w.low
    heads = [([occ, lp, *ids], m) for occ, lp, m, ids in lanes(cls)]
    state = WR.state_value(program_digest(low.circuit.program()[0]), cls, SR.standin_rows(cls, heads), window=RUN)
    _rows, win = WREC.commit(low, cls, w.slots, {**w.values, SS.SCAN_STATE: state}, RUN,
                             WREC.window_design(rule, low.circuit), MEMBER_UNITS, None, d / "window", 0,
                             strings=WR.leaf_strings, workers=1, lap=lambda _step: None, previous=previous)
    pins: dict[str, dict[str, Any]] = {}
    for p, v in sorted(w.values.items()):
        pins.setdefault(v.program, {})[p] = v.entry()
    (d / "registered.json").write_text(json.dumps([{"program": g, "values": e} for g, e in sorted(pins.items())]))
    return len(win.window.members)


def audit(d: Path, binaries: dict[str, Path], members: int, rule: str = RULE, workers: int = STAGE_WORKERS) -> dict[str, Any]:
    """`write`'s window in ``d`` audited under ``rule`` on a local challenger's coins (`two_members.audit`, a port for each
    of its ``members``), ``workers`` door stagings at once, the prover on every CPU -> its exit code, and its verdict or
    the refusal's text."""
    rc, summary, _out, said = TM.audit(d, d / "window", binaries, "--registered", str(d / "registered.json"),
                                       "--stage-workers", str(workers), "--lean-workers", str(LEAN_WORKERS), design=rule,
                                       ports=members, more={"RAYON_NUM_THREADS": str(os.cpu_count() or 1)})
    accepted = (summary.get("audit") or {}).get("accepted")
    refused = summary.get("refused") or (None if rc == 0 or accepted is not None else said[-4000:])
    return {"exit": rc, "verdict": None if accepted is None else "accept" if accepted else "reject", "refused": refused}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="a directory each form's window and audit go under")
    ap.add_argument("--form", action="append", choices=sorted(FORMS), help="a form to run; each of them unless given")
    ap.add_argument("--stage-workers", type=int, default=STAGE_WORKERS,
                    help=f"door stagings at once before the sample; default {STAGE_WORKERS}")
    a = ap.parse_args(argv)
    forms = {form: FORMS[form] for form in a.form or FORMS}
    built = build()
    rows: dict[str, dict[str, Any]] = {}
    members: dict[str, int] = {}
    for form, run_inputs in forms.items():
        d = a.out / form
        d.mkdir(parents=True, exist_ok=True)
        try:
            members[form] = write(d, built, run_inputs)
            rows[form] = {"written": True}
        except ValueError as e:
            rows[form] = {"written": False, "exit": None, "verdict": None, "refused": f"{type(e).__name__}: {e}"}
    try:
        binaries = TM.binaries(a.out, compiled=True)
    except TM.Missing as e:
        for form in members:
            rows[form] |= {"exit": None, "verdict": None, "refused": None, "not_run": str(e)}
        print(json.dumps(rows, sort_keys=True), flush=True)
        return NOT_RUN
    for form, n in members.items():
        rows[form] |= audit(a.out / form, binaries, n, workers=a.stage_workers)
    print(json.dumps(rows, sort_keys=True, default=str), flush=True)
    return 0 if len(members) == len(forms) else 1


if __name__ == "__main__":
    sys.exit(main())
