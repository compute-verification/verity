"""The difftest of θ's provenance check (`InferenceOnlyCheck.Theta`): the Python half.

`verity/protocols/policy/training_detection/inference_only/verifier/lean/scripts/theta_difftest_vectors.py` writes 1,218 declarations with θ, θ's
provenance and the service's trusted input (the runs' records, the run, its parameters and the registration log's θ
items), each expanded
gate by gate where the policy check gives a verdict, and `scripts/inference_only_reference.py`'s `check_theta` on each. `check`
runs the Lean half in its Lean audit (`runs` in that package's `lean-audit.json`): `InferenceOnlyCheck/ThetaDifftestMain.lean`
fails unless `InferenceOnlyCheck.Theta.check` gives Python's result on every case and `InferenceOnlyCheck.Theta.checkUnrolled` the same
on every expansion. As for the inference-only check's other two difftests, the audit checks the data against the record's SHA-256 and caches
its pass on the Lean package's files alone, so the first test is what says the data is still what the generator and the
reference write. The second checks that the random cases reach every refusal code and an acceptance, the third that each
pinned case gets the code it was built for, gate by gate as well, the fourth that a run's own record binds the Program
checked with θ empty (two served windows), the fifth that an entry of the `output` kind is refused as any unknown
kind is, and the sixth that θ holds what the registration log registers, from the first run and from a later one, and
never a value only a run's record registers.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from verity.circuits import codec

LEAN = Path(__file__).resolve().parents[7] / "verity" / "protocols" / "policy" / "training_detection" / "inference_only" / "verifier" / "lean"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, LEAN / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vectors = _load("theta_difftest_vectors")
reference = vectors.reference
RUN = json.loads((LEAN / "lean-audit.json").read_text())["runs"]["InferenceOnlyVerifier.ThetaDifftestMain"]


@pytest.mark.slow
def test_the_data_is_what_the_audit_pins(tmp_path):
    """All 1,218 cases, their expansions and the reference's results, byte for byte as the record pins them."""
    made = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in vectors.write(tmp_path).items()}
    assert made == RUN["data"]
    assert RUN["args"] == ["{baseline_difftest/cases.jsonl}", "{baseline_difftest/expanded.jsonl}",
                           "{baseline_difftest/python.jsonl}", str(vectors.total())]


def test_the_random_cases_reach_every_code():
    got = Counter()
    for seed in range(300):
        c = vectors.case(seed)["case"]
        out = reference.check_theta(c["instance"], c["trusted"])
        got[out.get("error")] += 1
        if "error" not in out:
            assert out == reference.check_desc(c["instance"])
    assert set(got) == set(vectors.CODES) | {None}


def test_the_pinned_cases_get_their_codes():
    """Two accepted, one per refusal code, a value only the runs' first record registers, an entry of the `output`
    kind, θ holding an input bound per run (`theta-not-registered`), a field of another JSON type than the string or null the check compares it with (`TYPED`),
    then two served windows, two accepted and two `run-program`; the unrolled check on each expansion gives the
    same."""
    pinned = vectors.pinned()
    assert [p["malformed"] for p in pinned] == [None, None, *vectors.CODES, "theta-unregistered", "theta-provenance",
                                                "theta-not-registered",
                                                *(code for _, code in vectors.TYPED), None, None, "run-program",
                                                "run-program"]
    for p in pinned:
        inst, tr = p["case"]["instance"], p["case"]["trusted"]
        out = reference.check_theta(inst, tr)
        assert out.get("error") == p["malformed"]
        if (e := vectors.expanded(p["case"])) is not None:
            assert reference.check_theta_unrolled(e["instance"], e["trusted"]) == out


def _relinked(log: list[dict], run: int, program: str) -> dict:
    """The log with record `run`'s program `program`, its chain and the run's digest recomputed."""
    log = copy.deepcopy(log)
    log[run]["program"] = program
    prev = None
    for r in log:
        r["previous"] = prev
        prev = reference.record_digest(r)
    return {"log": log, "run": reference.record_digest(log[run])}


def test_a_windows_record_binds_its_program_whatever_theta():
    """Two served windows with θ empty, one serving request 3 for one step and one requests 3 and 7 for two, each
    accepted on its own log. Each one's log with the other's Program is refused `run-program`, with no θ entry to reach
    `theta-unbound`. The refusal is the record's program alone: the first window's log with its record naming the
    second's Program instead is accepted, with the second's verdict."""
    a, b, ab, ba = vectors.pinned()[-4:]
    assert [p["window"] for p in (a, b)] == list(vectors.WINDOWS)
    for p in (a, b):
        inst, tr = p["case"]["instance"], p["case"]["trusted"]
        assert inst["theta"] == [] and inst["provenance"] == []
        assert reference.check_theta(inst, tr) == reference.check_desc(inst) and reference.check_desc(inst)["complies"]
    assert a["case"]["instance"]["program"] != b["case"]["instance"]["program"]
    assert ab["case"] == {"instance": b["case"]["instance"], "trusted": a["case"]["trusted"]}
    assert ba["case"] == {"instance": a["case"]["instance"], "trusted": b["case"]["trusted"]}
    for p in (ab, ba):
        out = reference.check_theta(p["case"]["instance"], p["case"]["trusted"])
        assert out["error"] == "run-program", out
    inst, tr = ab["case"]["instance"], ab["case"]["trusted"]
    run = [reference.record_digest(r) for r in tr["log"]].index(tr["run"])
    fixed = tr | _relinked(tr["log"], run, codec.program_digest(json.loads(inst["program"])))
    assert reference.check_theta(inst, fixed) == reference.check_desc(inst)


def test_an_output_entry_is_refused_as_an_unknown_kind():
    """θ holds registered public data only, never a run's output. The pinned `output` entry cites a port that an
    earlier record of the log holds under the root the run registers the parameter with: it is refused
    `theta-provenance`, the code of an entry of an unknown kind, while the registration log's θ item of that root, cited
    as `registered`, is accepted."""
    [p] = [p for p in vectors.pinned() if any(e.get("kind") == "output" for e in p["case"]["instance"].get("provenance", []))]
    inst, tr = p["case"]["instance"], p["case"]["trusted"]
    t, out = next((t, e) for t, e in enumerate(inst["provenance"]) if e["kind"] == "output")
    assert set(out) == {"kind", "record", "port", "root"}
    digests = [reference.record_digest(r) for r in tr["log"]]
    src = tr["log"][digests.index(out["record"])]
    assert reference.last_with(src, "roots", "port", out["port"])["root"] == out["root"]
    assert reference.check_theta(inst, tr)["error"] == "theta-provenance"
    unknown = inst | {"provenance": [*inst["provenance"][:t], out | {"kind": "weights"}, *inst["provenance"][t + 1:]]}
    assert reference.check_theta(unknown, tr)["error"] == "theta-provenance"
    value = next(e["value"] for e in tr["theta"] if e["root"] == out["root"])
    registered = {"kind": "registered", "value": value, "root": out["root"]}
    fixed = inst | {"provenance": [*inst["provenance"][:t], registered, *inst["provenance"][t + 1:]]}
    assert reference.check_theta(fixed, tr) == reference.check_desc(inst)


def test_theta_holds_what_the_registration_log_registers():
    """θ holds the registration log's θ items, whatever the runs' records register. The two pinned acceptances are of
    the first run and of the third, each entry naming a θ item under its root. The pinned run-registered case names,
    from the third run, a value the runs' first record registers under the cited root, as a window registers a table,
    and that no θ item holds: it is refused `theta-unregistered`, and with that record's entry among the θ items it is
    accepted."""
    pinned = vectors.pinned()
    first, third = pinned[0], pinned[1]
    [by_run] = [p for p in pinned[2 + len(vectors.CODES):] if p["malformed"] == "theta-unregistered"]
    for p, run in ((first, 0), (third, 2)):
        inst, tr = p["case"]["instance"], p["case"]["trusted"]
        digests = [reference.record_digest(r) for r in tr["log"]]
        assert tr["log"][0]["previous"] is None and digests.index(tr["run"]) == run
        assert inst["provenance"] and all(reference.item_of(tr["theta"], e["value"])["root"] == e["root"]
                                          for e in inst["provenance"])
        assert reference.check_theta(inst, tr) == reference.check_desc(inst)
    inst, tr = by_run["case"]["instance"], by_run["case"]["trusted"]
    digests = [reference.record_digest(r) for r in tr["log"]]
    [e] = [e for e in inst["provenance"] if reference.item_of(tr["theta"], e["value"]) is None]
    held = reference.last_with(tr["log"][0], "registered", "value", e["value"])
    assert held["root"] == e["root"] and digests.index(tr["run"]) == 2
    assert reference.check_theta(inst, tr)["error"] == "theta-unregistered"
    fixed = tr | {"theta": [*tr["theta"], {"kind": "theta", **held}]}
    assert reference.check_theta(inst, fixed) == reference.check_desc(inst)
