"""Pearl+'s run as a spec on the runtime (`PouwVerifier.PearlPlus.RunSpec`, which `pouw-pearlplus spec` hosts with its
statement said first), its two runs for an epoch. In each, the prover and the verifier ask the Lean loop for their moves, and the verifier's coin
session is its own private flip, its commitment and opening Lean's. In the run before serving the prover is given the
fixed operands' root, the verifier opens the salt coin after it, and the verifier's device keeps the salt session's
commitment. `run_spec_device.serve` then serves one pass at the served size (the pouw suite's `proved_pass`: k = 1,024
in 64 x 64 tiles) under that coin into the prover's device (`clear/spec_device.py`). The run after serving opens with the commitment
the verifier's device kept: the device gives the pass under it, then which tiles the sample opens are over their
inert-work bound, and in each run of one matrix multiplication (`MatmulSpec`) the files its tiles open from. Every
other byte is Lean's. Each run is accepted, the second by its last round, on the statement of what the check
publishes, which the Python verdict gives on the pass at a seeded sample session's coin, and so is each matrix
multiplication's.

About nine minutes on four cores. The specs' `#guard`s hold their coins and their refusals;
only here do their rounds meet the runtime, the prover's device and the last rounds' accept at the served size."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("torch")

import verity_difftest as D

from verity.channel import canonical
from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "verity" / "protocols" / "accounting" / "compute" / "pouw" / "verifier" / "lean" / "pearlplus"
#: the place of the run of forEach(matmul) in the order of the run on the statement
MATMULS = 6
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


RS = _module("pearl_c_vllm_run_spec_device", ROOT / "benchmarks" / "pouw" / "pearl_c_vllm" / "run_spec_device.py")
SD = _module("spec_device", ROOT / "verity" / "protocols" / "accounting" / "compute" / "pouw" / "prover" / "clear" / "spec_device.py")
PROTOCOL = SD.PROTOCOL
Device, salted, fixed_root = SD.Device, RS.salted, RS.fixed_root


def test_one_honest_run_of_each_is_accepted(tmp_path) -> None:
    exe = str(D.build(PACKAGE, "pouw-pearlplus"))
    device = Device(tmp_path / "run", loop.frame, canonical)
    kept: dict = {}
    coins, opening = salted(exe, fixed_root(tmp_path / "root"), b"pearl+ salt spec", kept)
    RS.serve(device, coins, opening)
    assert list(kept) == [PROTOCOL]

    spec = loop.Hosted.of((exe, "spec"), SD.ADAPTIVE)
    assert spec.parties == ("prover", "verifier")
    r = RS.after(exe, device, b"pearl+ run spec", kept)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    inner = int(SD.INNER)
    members = sorted(tuple(b["run"]) for b in bits if len(b["run"]) == 3)
    assert members and all(b["bit"] for b in bits), bits
    assert sorted({tuple(b["run"]) for b in bits} - set(members)) == [(), (inner,), (inner, MATMULS)]
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("prover", "verifier"): 1 + 2 + len(members), ("verifier", "prover"): 3}
    assert json.loads(RS.received(spec, r.transcripts["prover"], 0)) == coins
