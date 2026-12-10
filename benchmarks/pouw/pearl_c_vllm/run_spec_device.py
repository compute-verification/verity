"""The prover's device of Pearl+'s run as a spec on the runtime (`PouwVerifier.PearlPlus.RunSpec`, which `pouw-pearlplus
spec` hosts with its statement said first, `Core.Hosted.asAdaptive`): the run before the epoch is served (`salted`), and a device that serves one pass at the served size under
the coin that run opens, or reads an epoch the scheme served, and answers the rounds of the run after (`Device`). The
pass is the pouw suite's `proved_pass` (k = 1,024 in 64 x 64 tiles), which this loads from its test module by path."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from verity.channel import canonical
from verity.runtime import loop
from verity.runtime.framing import decode
from verity.runtime.runner import run

ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = "verity/pouw/pearl-plus/v1"
#: the id `pouw-pearlplus spec` serves Pearl+'s run under, and the run on the statement in its order
ADAPTIVE, INNER = f"adaptive({PROTOCOL})", "1"
MATMUL = "verity/pouw/pearl-plus/matmul/v1"
H100 = "pearl-c-h100-v1-h3"
#: the served size, the smallest whose work the check credits
SIZE = {"tile": (64, 64), "k": 1024, "k_min": 1024}
PASS_INDEX, EPOCH, SAMPLES = 0, 0, 3
#: the parameters of the run after the epoch is served
AFTER = {"after": {"epoch": EPOCH, "samples": SAMPLES}}


def _module(name: str, path: Path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


T = _module("test_pearl_c_vllm", ROOT / "tests" / "benchmarks" / "pouw" / "test_pearl_c_vllm.py")
SP = _module("pearl_c_vllm_served_passes", Path(__file__).resolve().parent / "served_passes.py")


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

    with patch.object(T, "weights_root", root), patch.object(T, "live_coin", coin):
        try:
            T.proved_pass(tmp, H100, live=PASS_INDEX, **SIZE)
        except _Stop:
            return seen["root"]
    raise RuntimeError("proved_pass asked for no salt coin")


def received(spec: loop.Hosted, log, place: int) -> bytes:
    """The message of round `place` of the run on the statement, as the party of the transcript `log` received it."""
    registry = loop.manifest(spec).registry
    got = [decode(registry, e.data) for e in log if e.dir == "in" and e.channel in spec.parties]
    (m,) = [m for m in got if m.fields["run"] == INNER and m.fields["place"] == place]
    return m.body


def salted(exe: str, root: bytes, seed: bytes, kept: dict, state: Path | None = None) -> tuple[dict, dict]:
    """One run of Pearl+'s spec before the epoch is served, where the prover is given the fixed operands' root `root`
    -> the salt session's commitment and its coin's opening, as the prover received them. The verifier's device keeps
    the commitment in `kept`, its kept store by spec id, and with `state` in ``STATE/verifier/kept.json`` too, where a
    later run of the verifier with that state directory reads it. Refuses unless the verifier accepts."""
    spec = loop.Hosted.of((exe, "spec"), ADAPTIVE)
    if spec.parties != ("prover", "verifier"):
        raise RuntimeError(f"Pearl+'s spec has the parties {spec.parties}")
    before = {"before": {"epoch": EPOCH, "pass_index": PASS_INDEX}}
    config = {"protocol": spec.id, "params": {"params": before},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", state, protocols={spec.id: loop.protocol(spec)}, seed=seed,
            authenticate=False, capabilities={"prover": {"given": loop.adaptive(None, root)}, "verifier": {"kept": kept}})
    if r.status != "completed" or r.outcomes["verifier"] != {"outcome": {"bit": True, "reason": None}, "refused": None}:
        raise RuntimeError(f"the run before serving is not accepted: {r.status} {r.outcomes}")
    coins, opening = (json.loads(received(spec, r.transcripts["prover"], place)) for place in (1, 3))
    return coins, opening


def after(exe: str, device: Device, seed: bytes, kept: dict | None = None, state: Path | None = None):
    """One run of Pearl+'s spec after the epoch is served, on the prover's device `device`, at the statement of what
    the check publishes (`Device.statement`) -> the run's result. The verifier's device holds what the run before
    serving kept: `kept`, or the kept store in its state directory `state`."""
    spec = loop.Hosted.of((exe, "spec"), ADAPTIVE)
    config = {"protocol": spec.id, "params": {"params": AFTER},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    verifier = {} if kept is None else {"kept": kept}
    return run(config, spec.parties, "simulated", state, protocols={spec.id: loop.protocol(spec)}, seed=seed,
               authenticate=False, capabilities={"prover": {"programs": device.programs(),
                                                            "given": loop.adaptive(device.statement(), b"")},
                                                 "verifier": verifier})


class Device:
    """The prover's device: it serves and retains the passes under the salt coin it was handed, in `tmp` in the layout
    the scheme retains an epoch in (``served.json``, ``coins.json`` and each ``pass-NNNNN/``), and gives the passes and
    every file they name for the sample. `w` is the window record W over the passes, which a later record may register
    more in, and `record` the digest of the record the run is on; its commitment names both, with the rounds the passes
    are (None: pass i is round i) and the rounds dropped before the coin. `opened` counts the tiles the run's sample
    opens. A tile is replayed in `fast_tile`'s batch forms where they take the scheme, each tile on its own job of at most
    `jobs`."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.paths, self.coins, self.w, self.record = tmp, [], None, None, None
        self.rounds, self.dropped, self.opened, self.jobs = None, [], 0, os.cpu_count() or 1

    @classmethod
    def of(cls, epoch: Path, w: dict, record: str | None = None) -> Device:
        """The device over the epoch the scheme served and retained in `epoch`, whose window record is `w`: the passes
        with calls ``served.json`` names, less the rounds a ``retention.json`` drops (`served_passes.retention`)."""
        d = cls(epoch)
        d.paths, rounds, dropped = SP.retention(epoch, json.loads((epoch / "served.json").read_text()))
        if (epoch / SP.RETENTION).exists():
            d.rounds, d.dropped = rounds, list(dropped)
        d.coins, d.w, d.record = json.loads((epoch / "coins.json").read_text()), w, record
        return d

    def serve(self, coins: dict, opening: dict) -> dict:
        """The pass under the salt coin `opening` opens -> the window record W over it."""
        live = T.Ch.LiveCommitment.from_json(coins), T.Ch.LiveOpening.from_json(opening)
        with patch.object(T, "live_coin", lambda after, entropy=7: live):
            path = T.proved_pass(self.tmp / "pass-00000", H100, live=PASS_INDEX, **SIZE)[0]
        units = len(json.loads(path.read_text())["matmuls"])
        (self.tmp / "coins.json").write_text(json.dumps(coins))
        (self.tmp / "served.json").write_text(json.dumps({"schema": SP.SERVED_SCHEMA, "passes": [
            {"pass": 0, "units": units, "manifest": str(path), "timed": True}]}))
        self.paths, self.coins = [path], coins
        self.w = T.PWR.record(self.manifests())
        return self.w

    def manifests(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in self.paths]

    def passes(self, data: bytes) -> bytes:
        if json.loads(data) != {"commitment": self.coins}:
            raise ValueError("asked for the passes under another commitment")
        record = hashlib.sha512(canonical(self.w)).hexdigest() if self.record is None else self.record
        return canonical({"manifests": self.manifests(), "record": record,
                          "window": {"dropped": self.dropped, "record": self.w, "rounds": self.rounds}})

    def epoch_coins(self):
        return T.VR.epoch_coins(self.tmp / "coins.json")

    def over(self, data: bytes) -> bytes:
        """The tiles the sample opens, each (pass, position, tile) -> those over their inert-work bound, as the
        Python verdict's replay of each finds them."""
        todo = [tuple(t) for t in json.loads(data)["tiles"]]
        self.opened += len(todo)
        passes = [T.VR.load(p, self.epoch_coins()) for p in self.paths]
        verdicts, _ = T.VR.replay(passes, todo, self.jobs, fast=True)
        return canonical({"over": [[i, tid] for i, tid, _, _, over, _ in verdicts if over]})

    def credited_matmuls(self) -> int:
        """The matrix multiplications of the retained passes that credit any cell."""
        passes = [T.VR.load(p, self.epoch_coins()) for p in self.paths]
        return sum(1 for p in passes for r in p.records if sum(T.VR.credited_cells(p.scheme, r)))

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
        """What the check publishes of the passes (`Protocol.publicJson` and `profileJson`), from the Python verdict's
        credit on them at a seeded sample session's coin: every sample lands on a credited tile, and none over its
        inert-work bound. Refuses where the verdict does not accept."""
        r = T.VR.verify_passes(self.paths, SAMPLES, self.jobs, "test", self.epoch_coins(), None, fast=True, window=self.w,
                               rounds=self.rounds, dropped=tuple(self.dropped), record=self.tmp / "statement-coin.json",
                               draw=T.challenger_sample())
        if r["answer"]["verdict"] != "accept":
            raise RuntimeError(r["line"])
        work, profile = r["answer"]["public"]["work"], r["answer"]["profile"]
        if (over := work["over_cap_draws"]) != 0:
            raise RuntimeError(f"{over} sampled tiles over their inert-work bound")
        public = {k: work[k] for k in ("checked_macs", "credited", "credited_tiles", "epsilon", "rho")}
        return {"profile": {"draws": SAMPLES, "drawn": SAMPLES, "passes": len(self.paths)},
                "public": {**public, "delta": profile["delta"]}}
