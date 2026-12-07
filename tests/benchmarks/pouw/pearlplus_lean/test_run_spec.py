"""Pearl+'s run as a spec on the runtime (`PouwVerifier.PearlPlus.RunSpec`, which `pouw-pearlplus spec` hosts): the
prover and the verifier each ask the Lean loop for their moves. The verifier's two coin sessions, the salt's and the
sample's, are its own private flips, and their commitments and openings are Lean's. The prover is given the fixed
operands' root, and its device serves one pass at the served size (the pouw suite's `proved_pass`: k = 1,024 in 64 x 64
tiles) under the salt coin the verifier opened, then gives the evidence and the files for the sample. Every other
byte is Lean's. One honest run is accepted by the run's check, on the statement of what the check publishes, which the
Python verdict gives on a pass of the same fixed operands under another salt session's coin.

About five minutes on four cores, most of it proving the pass twice. The spec's `#guard`s hold its coins and its
refusal; only here do its rounds meet the runtime, the prover's device and the check's accept at the served size."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("torch")

import verity_difftest as D

from verity.channel import canonical
from verity.runtime import loop
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "verity" / "protocols" / "accounting" / "compute" / "pouw" / "verifier" / "lean" / "pearlplus"
PROTOCOL = "verity/pouw/pearl-plus/v1"
H100 = "pearl-c-h100-v1-h3"
#: the served size, the smallest whose work the check credits
SIZE = {"tile": (64, 64), "k": 1024, "k_min": 1024}
PASS_INDEX, EPOCH, SAMPLES = 0, 0, 3
pytestmark = [pytest.mark.slow, pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")]


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


T = _module("test_pearl_c_vllm", ROOT / "tests" / "benchmarks" / "pouw" / "test_pearl_c_vllm.py")


class _Stop(Exception):
    pass


def fixed_root(tmp: Path) -> bytes:
    """The fixed operands' root of `proved_pass`'s weights, which it commits before it asks for its salt coin."""
    seen, real = {}, T.weights_root

    def root(roots):
        seen["root"] = real(roots)
        return seen["root"]

    def coin(after, entropy=7):
        raise _Stop

    with patch.object(T, "weights_root", root), patch.object(T, "live_coin", coin), pytest.raises(_Stop):
        T.proved_pass(tmp, H100, live=PASS_INDEX, **SIZE)
    return seen["root"]


def named(path: Path) -> list[str]:
    """Every file the pass's manifest names, by its path beside the manifest."""
    out: set[str] = set()

    def walk(j) -> None:
        if isinstance(j, dict):
            if isinstance(j.get("path"), str):
                out.add(j["path"])
            for v in j.values():
                walk(v)
        elif isinstance(j, list):
            for v in j:
                walk(v)

    walk(json.loads(path.read_text()))
    return sorted(out)


class Device:
    """The prover's device: it serves and retains the pass under the salt coin it is handed, and gives every file the
    pass names for the sample."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.paths = tmp, []

    def passes(self, data: bytes) -> bytes:
        j = json.loads(data)
        coins, opening = T.Ch.LiveCommitment.from_json(j["commitment"]), T.Ch.LiveOpening.from_json(j["opening"])
        with patch.object(T, "live_coin", lambda after, entropy=7: (coins, opening)):
            self.paths = [T.proved_pass(self.tmp / "pass-00000", H100, live=j["pass_index"], **SIZE)[0]]
        manifests = [json.loads(p.read_text()) for p in self.paths]
        w = T.PWR.record(manifests)
        return canonical({"manifests": manifests, "record": hashlib.sha512(canonical(w)).hexdigest(),
                          "window": {"dropped": [], "record": w, "rounds": None}})

    def evidence(self, data: bytes) -> bytes:
        return canonical({"files": [{f: hashlib.sha512((p.parent / f).read_bytes()).hexdigest() for f in named(p)}
                                    for p in self.paths]})

    def blobs(self, data: bytes) -> bytes:
        return loop.frame([(p.parent / f).read_bytes() for p in self.paths for f in named(p)])

    def programs(self) -> dict:
        return {"passes": self.passes, "evidence": self.evidence, "blobs": self.blobs}


def statement(tmp: Path) -> dict:
    """What the check publishes of one pass of the fixed operands at the served size (`Protocol.publicJson` and
    `profileJson`), from the Python verdict's credit on a seeded salt session's pass and a seeded sample session's
    coin: every sample lands on a credited tile, and none over its inert-work bound."""
    path = T.proved_pass(tmp, H100, live=PASS_INDEX, **SIZE)[0]
    r = T.VR.verify_passes([path], SAMPLES, 1, "test", T.VR.epoch_coins(path.parent / "coins.json"), None,
                           window=T.PWR.record([json.loads(path.read_text())]), record=tmp / "coin.json",
                           draw=T.challenger_sample())
    assert r["answer"]["verdict"] == "accept", r["line"]
    work, profile = r["answer"]["public"]["work"], r["answer"]["profile"]
    assert work["over_cap_draws"] == 0
    public = {k: work[k] for k in ("checked_macs", "credited", "credited_tiles", "epsilon", "rho")}
    return {"profile": {"draws": SAMPLES, "drawn": SAMPLES, "passes": 1},
            "public": {**public, "delta": profile["delta"]}}


def test_one_honest_run_is_accepted(tmp_path) -> None:
    spec = loop.Hosted.of((str(D.build(PACKAGE, "pouw-pearlplus")), "spec"), PROTOCOL)
    assert spec.parties == ("prover", "verifier")
    params = {"samples": SAMPLES, "epoch": EPOCH, "pass_index": PASS_INDEX}
    config = {"protocol": spec.id, "params": {"params": params, "statement": statement(tmp_path / "before")},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    device = Device(tmp_path / "run")
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"pearl+ run spec",
            authenticate=False,
            capabilities={"prover": {"given": fixed_root(tmp_path / "root"), "programs": {spec.id: device.programs()}}})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("prover", "verifier"): 4, ("verifier", "prover"): 4}
