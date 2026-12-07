"""Pearl+'s run as two specs on the runtime (`PouwVerifier.PearlPlus.RunSpec`, which `pouw-pearlplus spec` hosts). In
each, the prover and the verifier ask the Lean loop for their moves, and the verifier's coin session is its own private
flip, its commitment and opening Lean's. In the salt's run the prover is given the fixed operands' root, and the
verifier opens the salt coin after it. The prover's device then serves one pass at the served size (the pouw suite's
`proved_pass`: k = 1,024 in 64 x 64 tiles) under that coin. The run's is on the salt session's commitment, the
verifier's own message of the salt's run: the device gives the pass, then which tiles the sample opens are over their
inert-work bound, and in each run of one matrix multiplication (`MatmulSpec`) the files its tiles open from. Every
other byte is Lean's. Each run is accepted, the second by its last round, on the statement of what the check
publishes, which the Python verdict gives on the pass at a seeded sample session's coin, and so is each matrix
multiplication's.

About three minutes on four cores, most of it proving the pass. The spec's `#guard`s hold its coins and its refusal;
only here do its rounds meet the runtime, the prover's device and the check's accept at the served size."""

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
from verity.runtime.framing import decode
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "verity" / "protocols" / "accounting" / "compute" / "pouw" / "verifier" / "lean" / "pearlplus"
PROTOCOL = "verity/pouw/pearl-plus/v1"
SALT = PROTOCOL + "/salt"
MATMUL = "verity/pouw/pearl-plus/matmul/v1"
#: the place of the run of over(matmul) in the run's order
MATMULS = 5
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


def received(spec: loop.Hosted, log, place: int) -> bytes:
    """The message of the run's round `place`, as the party of the transcript `log` received it."""
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in log if e.dir == "in" and e.channel in spec.parties]
    (m,) = [m for m in got if m.fields["run"] == "" and m.fields["place"] == place]
    return m.body


def salted(exe: str, root: bytes, seed: bytes) -> tuple[dict, dict]:
    """One run of the salt's spec, where the prover is given the fixed operands' root `root` -> the salt session's
    commitment and its coin's opening, as the prover received them."""
    spec = loop.Hosted.of((exe, "spec"), SALT)
    assert spec.parties == ("prover", "verifier")
    config = {"protocol": spec.id, "params": {"params": {"epoch": EPOCH, "pass_index": PASS_INDEX}, "statement": None},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=seed,
            authenticate=False, capabilities={"prover": {"given": root}})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    coins, opening = (json.loads(received(spec, r.transcripts["prover"], place)) for place in (1, 3))
    return coins, opening


class Device:
    """The prover's device: it serves and retains the pass under the salt coin it was handed, and gives the pass and
    every file it names for the sample. `w` is the window record W over the pass, which a later record may register
    more in, and `record` the digest of the record the run is on; its commitment names both."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.paths, self.coins, self.w, self.record = tmp, [], None, None, None

    def serve(self, coins: dict, opening: dict) -> dict:
        """The pass under the salt coin `opening` opens -> the window record W over it."""
        live = T.Ch.LiveCommitment.from_json(coins), T.Ch.LiveOpening.from_json(opening)
        with patch.object(T, "live_coin", lambda after, entropy=7: live):
            self.paths = [T.proved_pass(self.tmp / "pass-00000", H100, live=PASS_INDEX, **SIZE)[0]]
        self.coins, self.w = coins, T.PWR.record(self.manifests())
        return self.w

    def manifests(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in self.paths]

    def passes(self, data: bytes) -> bytes:
        assert json.loads(data) == {"commitment": self.coins}
        record = hashlib.sha512(canonical(self.w)).hexdigest() if self.record is None else self.record
        return canonical({"manifests": self.manifests(), "record": record,
                          "window": {"dropped": [], "record": self.w, "rounds": None}})

    def over(self, data: bytes) -> bytes:
        """The tiles the sample opens, each (pass, position, tile) -> those over their inert-work bound, as the
        Python verdict's replay of each finds them."""
        todo = [tuple(t) for t in json.loads(data)["tiles"]]
        passes = [T.VR.load(p, T.VR.epoch_coins(p.parent / "coins.json")) for p in self.paths]
        verdicts, _ = T.VR.replay(passes, todo, 1)
        return canonical({"over": [[i, tid] for i, tid, _, _, over, _ in verdicts if over]})

    def files(self, data: bytes) -> bytes:
        """The files at `paths` beside the pass whose manifest's SHA-512 is `manifest`, each after its length."""
        asked = json.loads(data)
        (path,) = [p for p in self.paths if hashlib.sha512(canonical(json.loads(p.read_text()))).hexdigest()
                   == asked["manifest"]]
        return loop.frame([(path.parent / f).read_bytes() for f in asked["paths"]])

    def programs(self) -> dict:
        """The device's functions, by the id of the spec that names them."""
        return {PROTOCOL: {"passes": self.passes, "over": self.over}, MATMUL: {"files": self.files}}

    def statement(self) -> dict:
        """What the check publishes of the pass (`Protocol.publicJson` and `profileJson`), from the Python verdict's
        credit on it at a seeded sample session's coin: every sample lands on a credited tile, and none over its
        inert-work bound."""
        (path,) = self.paths
        r = T.VR.verify_passes([path], SAMPLES, 1, "test", T.VR.epoch_coins(path.parent / "coins.json"), None,
                               window=self.w, record=self.tmp / "coin.json", draw=T.challenger_sample())
        assert r["answer"]["verdict"] == "accept", r["line"]
        work, profile = r["answer"]["public"]["work"], r["answer"]["profile"]
        assert work["over_cap_draws"] == 0
        public = {k: work[k] for k in ("checked_macs", "credited", "credited_tiles", "epsilon", "rho")}
        return {"profile": {"draws": SAMPLES, "drawn": SAMPLES, "passes": 1},
                "public": {**public, "delta": profile["delta"]}}


def test_one_honest_run_of_each_is_accepted(tmp_path) -> None:
    exe = str(D.build(PACKAGE, "pouw-pearlplus"))
    device = Device(tmp_path / "run")
    coins, opening = salted(exe, fixed_root(tmp_path / "root"), b"pearl+ salt spec")
    device.serve(coins, opening)

    spec = loop.Hosted.of((exe, "spec"), PROTOCOL)
    assert spec.parties == ("prover", "verifier")
    params = {"coins": coins, "epoch": EPOCH, "samples": SAMPLES}
    config = {"protocol": spec.id, "params": {"params": params, "statement": device.statement()},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"pearl+ run spec",
            authenticate=False, capabilities={"prover": {"programs": device.programs()}})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    members = sorted(tuple(b["run"]) for b in bits if len(b["run"]) == 2)
    assert members and all(b["bit"] for b in bits), bits
    assert sorted({tuple(b["run"]) for b in bits} - set(members)) == [(), (MATMULS,)]
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("prover", "verifier"): 2 + len(members), ("verifier", "prover"): 2}
