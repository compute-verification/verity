"""`inference-only-record-check`, the record form (the Lean's `Record` and `RecordCount`) on one case, and
`verity/protocols/policy/training_detection/inference_only/verifier/lean/scripts/served_record_case.py`, which writes that case from a
served run's files with the reference's verdicts on it.

A made run's files stand in for a served run's: the record difftest's vectors' served class's shape at two slots and
three positions, its Program, circuit record, registration log, limits and count's limits each written as a file the
way a serve writes them. The first test is that the script reads them back as the vectors' own case, pins
included, and that its verdicts are the reference's. The second is each option's case, and the third `--format`'s on
every made case that states a format. The fourth is that the reference form-only, which the script runs, gives the
whole reference's verdict on every shaped case and walks no leaf. The fifth runs the compiled command on the
script's cases and on a refusal of each of the form's two expanded rules, and holds its two lines to the
reference's verdicts on every field.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import verity.circuits.layout

LEAN = Path(__file__).resolve().parents[7] / "verity" / "protocols" / "policy" / "training_detection" / "inference_only" / "verifier" / "lean"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, LEAN / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vectors = _load("record_difftest_vectors")
script = _load("served_record_case")
ref = script.ref
SERVED = "2x3 registered"
#: a key of a record's `registered` that the form reads nothing of and refuses, as a served record's key it does not
#: know: `--drop` takes it out
MORE = "unknown"
#: the two refusals the reference states as the Lean's rule and then expands leaf by leaf, unless form-only
EXPANDED = ("own-rows", "leaf-widths")
#: the shaped cases the compiled command is run on beside the script's: a refusal of each expanded rule, with its message
REFUSED = ("an edge from an output of two widths into a row of the same two widths",
           "2x3 one input run handed to two rows")
LINE = re.compile(r"\[\d+ s\] (check|count): (.*)")


@pytest.fixture(scope="module")
def shaped() -> dict[str, dict]:
    return {m["shape"]: m for m in vectors.shaped() + vectors.edged()}


def _files(case: dict, where: Path) -> list[str]:
    """`case` as a run's files under `where`, and the script's arguments that read them."""
    where.mkdir(parents=True, exist_ok=True)
    inst, tr = case["instance"], case["trusted"]
    (where / "program.json").write_text(inst["program"])
    (where / "circuit.json").write_text(inst["record"])
    logs = []
    for k, rec in enumerate(tr["log"]):
        logs.append(str(where / f"log{k}.json"))
        Path(logs[-1]).write_text(json.dumps(rec))
    (where / "limits.json").write_text(json.dumps({"alpha": inst["alpha"], "gamma": inst["gamma"]}))
    (where / "count.json").write_text(json.dumps(case["count"]))
    (where / "theta.json").write_text(json.dumps(tr["theta"]))
    return ["--program", str(where / "program.json"), "--record", str(where / "circuit.json"), "--log", *logs,
            "--theta", str(where / "theta.json"), "--limits", str(where / "limits.json"), "--count", str(where / "count.json")]


def _restated(case: dict, doc: dict) -> dict:
    """`case` with `doc` its record, the run's record committing that text."""
    record = script.circuit_bytes(doc).decode()
    log = [*case["trusted"]["log"][:-1], {**case["trusted"]["log"][-1]}]
    log[-1]["window"] = {**log[-1]["window"], "circuit": vectors.digest_of(record)}
    return {**case, "instance": {**case["instance"], "record": record}, "trusted": {**case["trusted"], "log": log}}


def _more(case: dict) -> dict:
    """`case` with a key `MORE` in its record's `registered`."""
    doc = json.loads(case["instance"]["record"])
    doc["registered"][MORE] = {}
    return _restated(case, doc)


def _as_written(made: dict) -> dict:
    """The case the script makes from made case `made`'s files: no SPOT wiring, no rows asked, and no `block_rows`. A
    made case may carry `block_rows`, the rows count's limits (`gamma`, `alpha`, `table`) for the difftest; the record
    check does not read them, so the script writes none, and the case it makes is the made case less that key."""
    return {**{k: v for k, v in made.items() if k != "block_rows"}, "spot": None, "rows": []}


def _written(args: list[str], out: Path, name: str, *more: str) -> tuple[dict, dict]:
    assert script.main([*args, "--out", str(out), "--name", name, *more]) == 0
    return (json.loads((out / f"{name}.case.json").read_text()),
            json.loads((out / f"{name}.reference.json").read_text()))


def _recut(nodes: list, desc: dict) -> None:
    """The root's input node, a batch of 32 `Input16_v1`, as 16 of `Input32_v1`, its reader's references unchanged:
    each 16-bit leaf it reads is half of a 32-bit gate (`refs.recut`)."""
    desc["callees"].append("Input32_v1")
    desc["definitions"]["Input32_v1"] = {"form": "primitive", "id": "Input32_v1", "params": [], "ret": ["Value", 32]}
    desc["types"] += [t for t in (["Value", 32], ["Array", 16, ["Value", 32]]) if t not in desc["types"]]
    nodes[0].update(fn=len(desc["callees"]) - 1, n=16, out=desc["types"].index(["Array", 16, ["Value", 32]]))


def test_a_read_at_another_width_is_refused_recut_unread():
    """`read_in_leaves`, taken as built; with its input node read at another width it is refused `recut-unread`,
    expanded and form-only, where the whole-leaf reading would resolve each 16-bit leaf to a whole gate."""
    rng = random.Random(1)
    c = vectors.read_in_leaves()
    roots = {p: vectors._hex(rng) for p in c.params}
    made = vectors.finish(rng, c, {p: vectors._registered(roots[p], c.params[p], 16) for p in c.params}, roots, [],
                          policy={})
    inst, tr = made["case"]["instance"], made["case"]["trusted"]
    assert ref.check_detail(inst, tr)["complies"]
    vectors._reroot(made, _recut)
    assert ref.reference.desc_program(inst["program"]).root.body.recut == {0: 2}
    for form_only in (False, True):
        assert ref.check_detail(inst, tr, form_only) == {"error": "recut-unread", "message": ref.RECUT_UNREAD}


def test_the_script_reads_a_runs_files_as_the_case_they_make(shaped, tmp_path):
    made = shaped[SERVED]["case"]
    assert "order" not in made["instance"] and made["trusted"]["run"] == ref.reference.record_digest(made["trusted"]["log"][-1])
    case, got = _written(_files(made, tmp_path / "run"), tmp_path / "out", "served")
    assert case == _as_written(made)
    assert case["instance"]["pins"] and case["count"]["table"]
    inst, tr = made["instance"], made["trusted"]
    assert got == {"check": ref.check_detail(inst, tr), "count": ref.count(inst, tr, made["count"])}
    assert got["check"]["complies"] and got["count"]["complies"]
    assert script.main([*_files(made, tmp_path / "run"), "--out", str(tmp_path / "only"), "--name", "n", "--case-only"]) == 0
    assert [p.name for p in (tmp_path / "only").iterdir()] == ["n.case.json"]


def test_each_option_makes_the_case_it_says(shaped, tmp_path):
    """`--unregister` leaves one weight the record reads out of the θ items, the runs' records as they were, and
    both rules refuse its fresh bits; `--no-pins` gives no pin, so the opening's ports are fresh too; a record with
    a key of `registered` the form refuses is the made case again once `--drop registered.KEY` takes the key out and
    points the run's record at the new text; and a key or a value the files lack is refused by name."""
    made = shaped[SERVED]["case"]
    args = _files(made, tmp_path / "run")
    _, held = _written(args, tmp_path / "out", "served")
    first = {e["value"]: e for e in made["trusted"]["theta"]}
    params = json.loads(made["instance"]["record"])["registered"]["params"]
    smallest = min((n, p) for p, n in params.items() if p in first)[1]
    largest = max((n, p) for p, n in params.items() if p in first)[1]
    for how, value in (("smallest", smallest), ("largest", largest), (largest, largest)):
        case, got = _written(args, tmp_path / "out", f"less-{how.replace('/', '-')}", "--unregister", how)
        assert [e["value"] for e in case["trusted"]["theta"]] == [v for v in first if v != value]
        assert {k: case["trusted"][k] for k in ("log", "run")} == {k: made["trusted"][k] for k in ("log", "run")}
        assert (got["check"]["failure"], got["count"]["failure"]) == ("nci", "fresh"), how
        assert got["check"]["unregistered"] > held["check"]["unregistered"], how
    case, got = _written(args, tmp_path / "out", "no-pins", "--no-pins")
    assert case["instance"]["pins"] == [] and got["check"]["openings"] > 0 == held["check"]["openings"]
    more = _more(made)
    case, got = _written(_files(more, tmp_path / "more"), tmp_path / "out", "more")
    assert got == {"check": {"error": "inputs"}, "count": {"error": "inputs"}}
    case, got = _written(_files(more, tmp_path / "more"), tmp_path / "out", "less-more", "--drop", f"registered.{MORE}")
    assert case == _as_written(made) and got == held
    inst, log = made["instance"], made["trusted"]["log"]
    limits = {"alpha": inst["alpha"], "gamma": inst["gamma"]}
    with pytest.raises(ValueError, match="registered has no such key"):
        script.served_case(inst["program"], inst["record"], log, limits, drop=("registered.nothing",))
    with pytest.raises(ValueError, match="no θ item registers such a value"):
        script.served_case(inst["program"], inst["record"], log, limits, theta=made["trusted"]["theta"],
                           unregister="weights/nothing")
    with pytest.raises(ValueError, match="has no format for nothing"):
        script.served_case(inst["program"], inst["record"], log, limits, formats=("nothing=-",))


def test_format_makes_the_case_of_a_record_with_that_format(shaped, tmp_path):
    """On every made case whose record states a format: `--format P=JSON` with P's own format, and with it taken
    out and set again, is the case as its files make it; with P's format out, a schema of another name and the
    other width, it is the case the files of a record so stated make, verdicts included. A schema of another name is
    refused `inputs` in every one, and no made case that complies does once its format is out or of the other
    width."""
    stating = {what: m["case"] for what, m in shaped.items()
               if json.loads(m["case"]["instance"]["record"]).get("registered", {}).get("formats")}
    said = set()
    for k, (what, made) in enumerate(stating.items()):
        doc = json.loads(made["instance"]["record"])
        p, own = sorted(doc["registered"]["formats"].items())[0]
        args, out = _files(made, tmp_path / f"run{k}"), tmp_path / "out"
        held = _written(args, out, f"{k}-made")
        said.add(held[1]["check"].get("error") or held[1]["check"]["complies"])
        assert _written(args, out, f"{k}-own", "--format", f"{p}={json.dumps(own)}") == held, what
        assert _written(args, out, f"{k}-again", "--format", f"{p}=-", "--format", f"{p}={json.dumps(own)}") == held, what
        for how, stated in (("out", None), ("other", {**own, "row_schema": "hm96-sha512/row/v3"}),
                            ("width", {**own, "word_bits": 16 if own["word_bits"] == 32 else 32})):
            formats = {q: f for q, f in {**doc["registered"]["formats"], p: stated}.items() if f}
            there = _restated(made, {**doc, "registered": {**doc["registered"], "formats": formats}})
            want = _written(_files(there, tmp_path / f"run{k}-{how}"), out, f"{k}-{how}-files")
            got = _written(args, out, f"{k}-{how}", "--format", f"{p}={json.dumps(stated) if stated else '-'}")
            assert got == want, (what, how)
            assert how != "other" or got[1] == {"check": {"error": "inputs"}, "count": {"error": "inputs"}}, what
            assert not (held[1]["check"].get("complies") and got[1]["check"].get("complies")), (what, how)
    assert said == {True, "formats", "inputs"}


def test_form_only_is_the_whole_references_verdict_and_walks_no_leaf(shaped, monkeypatch):
    """On every shaped case, and on the random cases broken in each way of the two expanded rules (`EXPANDED`) beside
    the first unbroken ones, the reference form-only gives the whole reference's two verdicts, refusals and their
    messages included; and it gives them with every leaf-by-leaf walk (`hands_on`, `lands_whole`, the root's
    gates through `resolve_gate`) made to fail if called."""
    turns = vectors._turns()
    ways = {s: vectors.WAYS[k % len(vectors.WAYS)] for s, k in turns.items()}
    seeds = [s for s, (stage, _) in ways.items() if stage in EXPANDED] + [s for s in range(40) if s not in turns]
    made = {**shaped, **{f"random {s}": vectors.case(s) for s in seeds}}
    assert {ways[s] for s in seeds if s in ways} == {(stage, how) for stage in EXPANDED for how in vectors.BROKEN.get(stage, ())}
    whole = {what: (ref.check_detail(m["case"]["instance"], m["case"]["trusted"]),
                    ref.count(m["case"]["instance"], m["case"]["trusted"], m["case"]["count"]))
             for what, m in made.items()}
    assert {c.get("error") for c, _ in whole.values()} >= {None, *EXPANDED}

    def walked(*_):
        raise AssertionError("form-only walked a leaf")
    for name in ("hands_on", "lands_whole"):
        monkeypatch.setattr(ref, name, walked)
    monkeypatch.setattr(verity.circuits.layout, "resolve_gate", walked)
    for what, m in made.items():
        inst, tr = m["case"]["instance"], m["case"]["trusted"]
        got = (ref.check_detail(inst, tr, form_only=True), ref.count(inst, tr, m["case"]["count"], form_only=True))
        assert got == whole[what], what


@pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")
def test_the_compiled_command_gives_the_references_verdicts(shaped, tmp_path):
    """`lake exe inference-only-record-check` on the script's cases, as written and with each option, and on the shaped
    refusals of `leaf-widths` and `own-rows`: its two lines are the reference's verdicts on every field."""
    import verity_difftest as D

    exe = D.build(LEAN, "inference-only-record-check")
    args = _files(shaped[SERVED]["case"], tmp_path / "run")
    cases = {}
    for name, more in (("served", ()), ("less-smallest", ("--unregister", "smallest")), ("no-pins", ("--no-pins",)),
                       ("less-openings", ("--drop", "registered.openings"))):
        _, cases[name] = _written(args, tmp_path / "out", name, *more)
    for k, what in enumerate(REFUSED):
        name = f"refused-{k}"
        (tmp_path / "out" / f"{name}.case.json").write_text(script.line(shaped[what]["case"]))
        cases[name] = script.verdicts(shaped[what]["case"])
    assert {cases[f"refused-{k}"]["check"]["error"] for k in range(len(REFUSED))} == {"leaf-widths", "own-rows"}
    for name, want in cases.items():
        p = subprocess.run([str(exe), str(tmp_path / "out" / f"{name}.case.json")], capture_output=True, text=True)
        assert p.returncode == 0, (name, p.stderr)
        got = dict(m.groups() for m in map(LINE.fullmatch, p.stdout.splitlines()) if m)
        assert {k: json.loads(v) for k, v in got.items()} == want, name
