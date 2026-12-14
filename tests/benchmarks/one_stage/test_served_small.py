"""`served_small`: the adapter's served window written in each of its two forms, at TINY, holds what the one-stage audit's
arguments name, and only the run-inputs form names run inputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from verity.commitments import docket_digest as DD
from verity.commitments import domains as DM
from verity.commitments.periods import interface as IF

HERE = Path(__file__).resolve().parents[3] / "benchmarks" / "one_stage"
sys.path.insert(0, str(HERE.parent / "prove_path"))
sys.path.insert(0, str(HERE))
import records_audit as RA  # noqa: E402
import served_small as SM  # noqa: E402


@pytest.fixture
def adapter_tests(monkeypatch):
    """The vLLM suite's test package as ``tests`` for one test: this suite's own tests import the root's ``tests``."""
    for name in [k for k in sys.modules if k == "tests" or k.startswith("tests.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(HERE.parents[1] / "tests" / "adapters" / "vllm"))
    yield
    for name in [k for k in sys.modules if k == "tests" or k.startswith("tests.")]:
        del sys.modules[name]


@pytest.mark.slow
def test_each_form_holds_what_the_audits_arguments_name(adapter_tests, tmp_path):
    """At TINY, each form's window is what the audit reads before any sample (`records_audit.verifier_window` under
    `served_small.RULE`), its ``--registered`` pins every weight the circuit reads, its own value is the scan state
    alone, and each registered read opens against those; the run-inputs form's record names the embedding read's row,
    salt and path, each from a run input node, and the lowered form's none. Each docket is chained right after the
    earlier record it is written after, none of whose values it takes (the audit's ``--after``, `records_audit.chained`).
    What no cheaper test reaches: `Window.close`
    and `Window.write` on the adapter's served window in each form. Slow (minutes) for the two closes."""
    from tests.program.predict import test_steps as S
    from tests.program.predict import test_window_rows as TW
    from verity_vllm.program.predict import scan_state as SS

    built = SM.build((S.TINY, TW.CLASS, TW.GRAIN))
    earlier = {"format": DM.REGISTRATION, "registered": [], "previous": None}
    named = {}
    for form, run_inputs in SM.FORMS.items():
        d = tmp_path / form
        d.mkdir()
        assert SM.write(d, built, run_inputs, previous=DD.digest(earlier)) > 0
        mine, doc, _sets = RA.verifier_window(d / "window", SM.RULE, None)
        rec = json.loads((d / "window" / "registration.json").read_text())
        pins = RA.pinned(json.loads((d / "registered.json").read_text()))
        ties, untied = RA.window_pins(rec["window"], doc, RA.catalog_resolve, rec)
        assert (ties, sorted(untied)) == ({}, [SS.SCAN_STATE])
        assert sorted(pins) == sorted(set(doc["registered"]["params"]) - {SS.SCAN_STATE})
        assert IF.registered_file(doc, mine, pins | untied, rec.get("roots") or ())
        fresh, w_pins = RA.tie_of(doc, None, None, RA.phase_values(rec, IF.declarations(doc)[2].values), frozenset(pins))
        tied = RA.chained(fresh, earlier, rec)
        assert tied["log"] == [earlier] and set(tied["registered"]) == {SS.SCAN_STATE} and w_pins == {}
        named[form] = {(r.reader.split("{")[0], r.port, r.param.split("/")[0]) for r in IF.run_inputs_of(doc)}
    assert named == {"lowered": set(),
                     "run-inputs": {("EmbeddingRead_v3", p, "input") for p in ("row", "salt", "path")}}
