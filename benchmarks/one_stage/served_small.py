"""The vLLM adapter's own served window at the smallest class whose every unit Flock proves, through the one-stage audit
(`records_audit.py audit`, as `two_members.audit` runs it) in each of two forms of the same circuit: as lowered, and with
its run inputs (`interface.Circuit`'s ``run_inputs``), each input port nothing else fills read from its run input node.

    python benchmarks/one_stage/served_small.py --out DIR

It prints one JSON line: for each form, whether its window was written, the audit's exit code, and its verdict or the
refusal's text. Where this machine lacks the audit's binaries (`two_members.binaries`) it writes both windows, runs no
audit and exits `NOT_RUN`."""
from __future__ import annotations

import argparse
import dataclasses
import json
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
    """The window written to ``d / "window"`` as `prove_path.py window-commit` writes one (its scan state a stand-in,
    the window's own value under its run root), in the run-inputs form or as lowered, under the design ``rule`` names
    over it, its docket chained right after the record of digest ``previous`` where one is given, and the weights'
    registered entries the verifier pins before the run, ``d / "registered.json"`` (the audit's ``--registered``) ->
    its members."""
    from verity.circuits.codec import program_digest
    from verity.commitments.periods import interface as IF
    from verity.protocols.accounting.network.prover import scan_state_rows as SR
    from verity.protocols.proof.spot.prover import docket as DK
    from verity_vllm.program.predict import scan_state as SS
    from verity_vllm.program.predict import window_rows as WR
    from verity_vllm.program.predict.window_record import window_design

    w, cls = built
    circuit = dataclasses.replace(w.low.circuit, run_inputs=True) if run_inputs else w.low.circuit
    heads = [([occ, lp, *ids], m) for occ, lp, m, ids in lanes(cls)]
    state = WR.state_value(program_digest(circuit.program()[0]), cls, SR.standin_rows(cls, heads), window=RUN)
    values = {**w.values, SS.SCAN_STATE: state}
    win = IF.Window(circuit, RUN, window_design(rule, circuit), MEMBER_UNITS, registered=values, forms=WR.FORMS)
    win.supply()
    WR.Rows(w.low, w.slots, values).record(win)
    win.write(win.close(), d / "window", {"served_small": {"run_inputs": run_inputs}}, registrar=DK, previous=previous)
    pins: dict[str, dict[str, Any]] = {}
    for p, v in sorted(w.values.items()):
        pins.setdefault(v.program, {})[p] = v.entry()
    (d / "registered.json").write_text(json.dumps([{"program": g, "values": e} for g, e in sorted(pins.items())]))
    return len(win.window.members)


def audit(d: Path, binaries: dict[str, Path], members: int, rule: str = RULE) -> dict[str, Any]:
    """`write`'s window in ``d`` audited under ``rule`` on a local challenger's coins (`two_members.audit`, a port for each
    of its ``members``) -> its exit code, and its verdict or the refusal's text."""
    rc, summary, _out, said = TM.audit(d, d / "window", binaries, "--registered", str(d / "registered.json"),
                                       design=rule, ports=members)
    accepted = (summary.get("audit") or {}).get("accepted")
    refused = summary.get("refused") or (None if rc == 0 or accepted is not None else said[-4000:])
    return {"exit": rc, "verdict": None if accepted is None else "accept" if accepted else "reject", "refused": refused}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path, help="a directory each form's window and audit go under")
    a = ap.parse_args(argv)
    built = build()
    rows: dict[str, dict[str, Any]] = {}
    members: dict[str, int] = {}
    for form, run_inputs in FORMS.items():
        d = a.out / form
        d.mkdir(parents=True, exist_ok=True)
        try:
            members[form] = write(d, built, run_inputs)
            rows[form] = {"written": True}
        except ValueError as e:
            rows[form] = {"written": False, "exit": None, "verdict": None, "refused": f"{type(e).__name__}: {e}"}
    try:
        binaries = TM.binaries(a.out)
    except TM.Missing as e:
        for form in members:
            rows[form] |= {"exit": None, "verdict": None, "refused": None, "not_run": str(e)}
        print(json.dumps(rows, sort_keys=True), flush=True)
        return NOT_RUN
    for form, n in members.items():
        rows[form] |= audit(a.out / form, binaries, n)
    print(json.dumps(rows, sort_keys=True, default=str), flush=True)
    return 0 if len(members) == len(FORMS) else 1


if __name__ == "__main__":
    sys.exit(main())
