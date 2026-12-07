"""A served run's files as one case of the record form, and the reference's verdict on it.

The form (the Lean's `Record`) reads an instance (the Program's text, the circuit record's text, Γ, α and the pins)
and the trusted input (the runs' registration records, the digest of the run's own and the registration log's θ
items); its count
(`RecordCount`) reads the count's limits beside them. A served run writes each as a file. This reads those
files as they are and writes the case, ``NAME.case.json`` (a line of the record difftest's cases, which
``lake exe inference-only-record-check`` reads), and the reference's two verdicts on it, ``NAME.reference.json``:
``{"check", "count"}``, `inference_only_record_reference.check_detail` and `count`, what `inference-only-record-check` prints.

    python served_record_case.py --program P --record C --log FIRST ... RUN --limits L --out DIR --name NAME
        [--theta T] [--count B] [--unregister smallest|largest|PARAMETER] [--drop registered.KEY] [--format P=JSON|P=-]
        [--no-pins] [--case-only]

- ``--program``: the Program's v1 descriptor. ``--record``: the circuit record, the bytes the run's record commits.
- ``--log``: the runs' registration records, the first first and the run's own last.
- ``--theta``: the registration log's θ items, a JSON list, as its view publishes them (`core-registration`'s public
  output on the deployment's log); without it there are none, and no parameter is θ.
- ``--limits``: ``{"alpha": [num, den], "gamma": Γ}``, the limits the run fixed; other keys are not read.
- ``--count``: ``{"table", "c", "k", "n"}``, the count's limits; without it they are empty and the count refuses them.
- The pins are the closure digests of the Definitions the record's openings name as their readers; ``--no-pins``
  gives none.
- ``--case-only``: the case alone, not the reference's verdicts.

Three options make a case the run did not write, and the case's name should say so:

- ``--unregister``: the θ items without one parameter's, so the registration log never registered it. ``smallest``
  and ``largest`` choose by words among the parameters the record reads that a θ item registers.
- ``--drop registered.KEY``: the record without that key of its ``registered``, and the run's own record pointed
  at the new text. The run committed no such text: a stand-in, to read what the form says past that key.
- ``--format P=JSON``: the record with parameter P's row format (``registered.formats``) that JSON object, or with
  none where it is ``-``, and the run's own record pointed at the new text, as ``--drop`` does.

The reference runs form-only (`check_detail`'s ``form_only``): its leaf-by-leaf expansions of `own-rows` and
`leaf-widths` visit every leaf of every row of every unit, more than a served class's circuit lets it walk, so on
such a case it holds the Lean's rules and not what they stand for. The verdicts are for the private record and are
never published.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from verity.commitments.periods.interface import circuit_bytes


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ref = _load("inference_only_record_reference")
reference = ref.reference
#: the count's limits where none are given: an empty table and nothing allowed
NO_COUNT = {"table": {}, "c": 0, "k": 0, "n": 0}


def rechained(log: list[dict]) -> list[dict]:
    """The log with each record's ``previous`` the digest of the record before it."""
    out: list[dict] = []
    for rec in log:
        out.append({**rec, "previous": reference.record_digest(out[-1]) if out else None})
    return out


def served_case(program: str, record: str, log: list[dict], limits: dict, count: dict | None = None, *,
                theta: list[dict] | tuple[dict, ...] = (), unregister: str | None = None, drop: tuple[str, ...] = (),
                formats: tuple[str, ...] = (), pins: bool = True) -> tuple[dict, list[str]]:
    """The case the files make, and what of it the run did not write (empty for the run's own). `program` and
    `record` are the files' text, `log` their records in order, the run's own last, and `theta` the registration
    log's θ items."""
    doc, log, theta = json.loads(record), list(log), list(theta)
    changed = []

    def restated(what: str) -> None:
        nonlocal record
        record = circuit_bytes(doc).decode()
        log[-1] = {**log[-1], "window": {**log[-1]["window"], "circuit": hashlib.sha512(record.encode()).hexdigest()}}
        changed.append(f"the record {what}, the run's record pointed at it (a stand-in)")

    def as_served(option: str) -> None:
        if circuit_bytes(doc).decode() != record:
            raise ValueError(f"{option}: the record is not in the form a serve writes, so its text can't be made again")

    for key in drop:
        head, _, k = key.partition(".")
        if head != "registered" or k not in doc.get("registered", {}):
            raise ValueError(f"--drop {key}: the record's registered has no such key")
        as_served("--drop")
        del doc["registered"][k]
        restated(f"without registered.{k}")
    for spec in formats:
        p, _, f = spec.partition("=")
        as_served("--format")
        stated = doc["registered"].setdefault("formats", {})
        if f == "-":
            if p not in stated:
                raise ValueError(f"--format {p}=-: the record has no format for {p}")
            del stated[p]
        else:
            stated[p] = json.loads(f)
        restated(f"with {p}'s format {f}")
    if unregister:
        held = {e.get("value") for e in theta}
        read = sorted((n, p) for p, n in doc["registered"]["params"].items() if p in held)
        name = {"smallest": read[0][1], "largest": read[-1][1]}.get(unregister, unregister) if read else unregister
        kept = [e for e in theta if e.get("value") != name]
        if len(kept) == len(theta):
            raise ValueError(f"--unregister {name}: no θ item registers such a value")
        theta = kept
        changed.append(f"the θ items without {name} ({doc['registered']['params'].get(name)} words in the record), "
                       f"{len(kept)} items left")
    if changed:
        log = rechained(log)
    readers = sorted({o["reader"] for o in doc.get("registered", {}).get("openings", [])})
    desc = json.loads(program)
    inst = {"program": program, "record": record, "gamma": limits["gamma"], "alpha": limits["alpha"],
            "pins": sorted({ref.closure_digest(desc, t) for t in readers}) if pins else []}
    tr = {"log": log, "run": reference.record_digest(log[-1]), "params": [], "theta": theta}
    case = {"instance": inst, "trusted": tr, "spot": None, "rows": [],
            "count": {k: (count or NO_COUNT)[k] for k in ref.LIMITS}}
    return case, changed


def verdicts(case: dict) -> dict:
    """The reference's two verdicts on `case`, form-only: the rate rule's whole verdict and the count's."""
    inst, tr = case["instance"], case["trusted"]
    return {"check": ref.check_detail(inst, tr, form_only=True),
            "count": ref.count(inst, tr, case["count"], form_only=True)}


def line(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--program", type=Path, required=True)
    ap.add_argument("--record", type=Path, required=True)
    ap.add_argument("--log", type=Path, nargs="+", required=True)
    ap.add_argument("--theta", type=Path)
    ap.add_argument("--limits", type=Path, required=True)
    ap.add_argument("--count", type=Path)
    ap.add_argument("--unregister")
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--format", action="append", default=[])
    ap.add_argument("--no-pins", action="store_true")
    ap.add_argument("--case-only", action="store_true", help="write the case and not the reference's verdicts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args(argv)

    record = a.record.read_bytes().decode()
    try:
        case, changed = served_case(
            a.program.read_text(), record, [json.loads(p.read_text()) for p in a.log], json.loads(a.limits.read_text()),
            json.loads(a.count.read_text()) if a.count else None,
            theta=json.loads(a.theta.read_text()) if a.theta else (), unregister=a.unregister, drop=tuple(a.drop), formats=tuple(a.format), pins=not a.no_pins)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    inst, tr = case["instance"], case["trusted"]
    print(f"case {a.name}: record SHA-512 {hashlib.sha512(record.encode()).hexdigest()[:16]}…, log of {len(tr['log'])} "
          f"records, {len(tr['theta'])} θ items, {len(inst['pins'])} pins; changed from the run's files: {'; '.join(changed) or 'nothing'}")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"{a.name}.case.json").write_text(line(case))
    if a.case_only:
        return 0
    got = verdicts(case)
    (a.out / f"{a.name}.reference.json").write_text(line(got))
    print(f"check: {json.dumps(got['check'], sort_keys=True)}")
    print(f"count: {json.dumps(got['count'], sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
