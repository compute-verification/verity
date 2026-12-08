"""One honest run of remote's list and one of onsite's that its Lean verifier accepts, each the lists benchmark's run
(`benchmarks/lists/run.py`: its epoch, its list built from its subprotocols' names, every party on the
runtime, on a CPU). The verifier's bit is accept, and each entry's.

About half an hour on four cores, so they run only with `VERITY_SLOW=1`. Each entry's run is accepted alone in its own
suite, and the composition difftest's list never accepts; only here do a list's entries, tied on real cases, run as
one list among its parties."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

from verity_difftest import settings as opt

ROOT = Path(__file__).resolve().parents[3]
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]
OPT_IN = pytest.mark.skipif(opt.get("VERITY_SLOW") != "1", reason="about half an hour on four cores: VERITY_SLOW=1")


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


L = _module("lists_run", ROOT / "benchmarks" / "lists" / "run.py")


@pytest.fixture(scope="module")
def phase(tmp_path_factory) -> tuple:
    try:
        return L.phase(tmp_path_factory.mktemp("phase"))
    except L.TM.Missing as e:
        pytest.skip(str(e))


def _accepted(id: str, phase: tuple) -> None:
    args = L.arguments(id, phase)
    r = L.run_list(id, L.built(id), args)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert L.accepted(r)
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    # the entries' runs are inside the run on the statement, and an entry's own runs (Pearl+'s run of over(matmul) and
    # its members) record below the entry's place
    at = L.place(id)
    assert sorted((b["run"], b["bit"]) for b in bits if len(b["run"]) <= 2) == \
        [([], True), ([at], True)] + [([at, k], True) for k in range(len(args[0]))]
    assert all(b["bit"] for b in bits), bits


@OPT_IN
def test_remotes_list_accepts_one_honest_run(phase):
    _accepted(L.REMOTE, phase)


@OPT_IN
def test_onsites_list_accepts_one_honest_run(phase):
    _accepted(L.ONSITE, phase)
