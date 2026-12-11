"""The prover's device of Pearl+'s run after the epoch is served, as a spec on the runtime (`PouwVerifier.PearlPlus.RunSpec`,
which `pouw-pearlplus spec` hosts with its statement said first, `Core.Hosted.asAdaptive`): it reads an epoch the scheme
retained and answers the rounds of the run after (`Device`), replaying tiles on the reference replay (`verify_run`)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from verity.protocols.accounting.compute.pouw.prover.serving.pearl_c import window as PWR

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_run as VR

PROTOCOL = "verity/pouw/pearl-plus/v1"
#: the id `pouw-pearlplus spec` serves Pearl+'s run under, and the run on the statement in its order
ADAPTIVE, INNER = f"adaptive({PROTOCOL})", "1"
MATMUL = "verity/pouw/pearl-plus/matmul/v1"
EPOCH, SAMPLES = 0, 3
#: the parameters of the run after the epoch is served
AFTER = {"after": {"epoch": EPOCH, "samples": SAMPLES}}


class Device:
    """The prover's device: the passes retained in `tmp` in the layout the scheme retains an epoch in (``served.json``,
    ``coins.json`` and each ``pass-NNNNN/``), and every file they name for the sample. `w` is the window record W over the
    passes, which a later record may register more in, and `record` the digest of the record the run is on; its
    commitment names both, with the rounds the passes are (None: pass i is round i) and the rounds dropped before the
    coin. `opened` counts the tiles the run's sample opens. A tile is replayed in `fast_tile`'s batch forms where they
    take the scheme, each tile on its own job of at most `jobs`. `frame` and `canonical` are the wire's: the runtime's
    framing (`loop.frame`) and canonical JSON (`verity.channel.canonical`), which whoever builds the device passes."""

    def __init__(self, tmp: Path, frame: Callable[[list[bytes]], bytes], canonical: Callable[[Any], bytes]) -> None:
        self.frame, self.canonical = frame, canonical
        self.tmp, self.paths, self.coins, self.w, self.record = tmp, [], None, None, None
        self.rounds, self.dropped, self.opened, self.jobs = None, [], 0, os.cpu_count() or 1

    @classmethod
    def of(cls, epoch: Path, w: dict, record: str | None = None, *, frame: Callable[[list[bytes]], bytes],
           canonical: Callable[[Any], bytes]) -> Device:
        """The device over the epoch the scheme served and retained in `epoch`, whose window record is `w`: the passes
        with calls ``served.json`` names, less the rounds a ``retention.json`` drops (`pearl_c.window.retention`)."""
        d = cls(epoch, frame, canonical)
        d.paths, rounds, dropped = PWR.retention(epoch, json.loads((epoch / "served.json").read_text()))
        if (epoch / PWR.RETENTION).exists():
            d.rounds, d.dropped = rounds, list(dropped)
        d.coins, d.w, d.record = json.loads((epoch / "coins.json").read_text()), w, record
        return d

    def manifests(self) -> list[dict]:
        return [json.loads(p.read_text()) for p in self.paths]

    def passes(self, data: bytes) -> bytes:
        if json.loads(data) != {"commitment": self.coins}:
            raise ValueError("asked for the passes under another commitment")
        record = hashlib.sha512(self.canonical(self.w)).hexdigest() if self.record is None else self.record
        return self.canonical({"manifests": self.manifests(), "record": record,
                          "window": {"dropped": self.dropped, "record": self.w, "rounds": self.rounds}})

    def epoch_coins(self):
        return VR.epoch_coins(self.tmp / "coins.json")

    def over(self, data: bytes) -> bytes:
        """The tiles the sample opens, each (pass, position, tile) -> those over their inert-work bound, as the
        Python verdict's replay of each finds them."""
        todo = [tuple(t) for t in json.loads(data)["tiles"]]
        self.opened += len(todo)
        passes = [VR.load(p, self.epoch_coins()) for p in self.paths]
        verdicts, _ = VR.replay(passes, todo, self.jobs, fast=True)
        return self.canonical({"over": [[i, tid] for i, tid, _, _, over, _ in verdicts if over]})

    def credited_matmuls(self) -> int:
        """The matrix multiplications of the retained passes that credit any cell."""
        passes = [VR.load(p, self.epoch_coins()) for p in self.paths]
        return sum(1 for p in passes for r in p.records if sum(VR.credited_cells(p.scheme, r)))

    def files(self, data: bytes) -> bytes:
        """The files at `paths` beside the pass whose manifest's SHA-512 is `manifest`, each after its length."""
        asked = json.loads(data)
        (path,) = [p for p in self.paths if hashlib.sha512(self.canonical(json.loads(p.read_text()))).hexdigest()
                   == asked["manifest"]]
        return self.frame([(path.parent / f).read_bytes() for f in asked["paths"]])

    def programs(self) -> dict:
        """The device's functions, by the id of the spec that names them."""
        return {PROTOCOL: {"passes": self.passes, "over": self.over}, MATMUL: {"files": self.files}}

    def statement(self, sample) -> dict:
        """What the check publishes of the passes (`Protocol.publicJson` and `profileJson`): the Python verdict's credit
        on them under `sample`, the sample session `verify_run.verify_passes` takes. Refuses where the verdict does not
        accept, or where a sampled tile is over its inert-work bound."""
        r = VR.verify_passes(self.paths, SAMPLES, self.jobs, "test", self.epoch_coins(), None, fast=True, window=self.w,
                             rounds=self.rounds, dropped=tuple(self.dropped), record=self.tmp / "statement-coin.json",
                             draw=sample)
        if r["answer"]["verdict"] != "accept":
            raise RuntimeError(r["line"])
        work, profile = r["answer"]["public"]["work"], r["answer"]["profile"]
        if (over := work["over_cap_draws"]) != 0:
            raise RuntimeError(f"{over} sampled tiles over their inert-work bound")
        public = {k: work[k] for k in ("checked_macs", "credited", "credited_tiles", "epsilon", "rho")}
        return {"profile": {"draws": SAMPLES, "drawn": SAMPLES, "passes": len(self.paths)},
                "public": {**public, "delta": profile["delta"]}}
