"""What the memory specs' device tests share: each spec hosted from its Lean package, the adapter's store
(`weight_store.Store`) encoded on the CPU, and the prover's device in a process of its own (`verity.runtime.process`'s
`protocol` and `capabilities`, the device's data `child`'s)."""

from __future__ import annotations

import dataclasses
import fcntl
import functools
import itertools
import json
import pickle
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import verity_difftest as D

from verity.protocols.accounting.memory.pous.prover import period_device, weight_store, wipe_device, wipe_store
from verity.protocols.accounting.memory.pous.verifier import period
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[5]
MEMORY = ROOT / "verity/protocols/accounting/memory"
SCHEME = "p2-16448/v4"
SALT_SOURCE = bytes([0xA5]) * 32
#: the audit's binding each run's session id is derived from
AUDIT = bytes(range(64))


def spec(kind: str) -> tuple[Path, str, str]:
    """The Lake package, executable and id of the spec `kind` names (`pous`, `wipe` or `p2`); P2's modules load only
    for P2's, so that the PoUS suites read none of PoUB."""
    if kind == "pous":
        return MEMORY / "pous/verifier/check", "pous-run-protocol", period.PROTOCOL
    if kind == "wipe":
        return MEMORY / "pous/attester/lean", "wipe-protocol", WP.PROTOCOL
    from verity.protocols.accounting.memory.poub.verifier import p2_case, p2_parties
    return MEMORY / "poub/verifier/lean", p2_case.EXE, p2_parties.ID


def hosted(kind: str) -> loop.Hosted:
    """The spec `kind` names (`spec`), its statement said in the run, built under its package's build lock."""
    package, exe, id = spec(kind)
    if kind != "p2":
        return loop.Hosted.of((str(D.build(package, exe)), "spec"), f"adaptive({id})")
    from verity.protocols.accounting.memory.poub.verifier import p2_lean
    p2_lean.BUILD_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(p2_lean.BUILD_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = subprocess.run(["lake", "build", exe], cwd=package, capture_output=True, text=True)
    if p.returncode != 0:
        raise D.BuildError(f"lake build {exe} in {package} failed: {p.stdout[-4000:]}{p.stderr[-4000:]}")
    return loop.Hosted.of((str(package / ".lake" / "build" / "bin" / exe), "spec"), f"adaptive({id})")


@functools.cache
def store(blocks_per_segment: int) -> weight_store.Store:
    """A real `weight_store.Store` of one small int8 tensor at the registered scheme's point but `blocks_per_segment`
    blocks in its one segment, encoded on the CPU (`weight_store.geometry` so narrowed while it encodes)."""
    import torch

    w = {"a.weight": torch.randint(-128, 128, (6, 40), dtype=torch.int8, generator=torch.Generator().manual_seed(7))}
    geometry = weight_store.geometry
    narrow = dataclasses.replace(geometry(SCHEME), blocks_per_segment=blocks_per_segment)
    weight_store.geometry = lambda _scheme: narrow
    try:
        layout, commitment = weight_store.commit(SCHEME, w)
        return weight_store.encode(layout, w, commitment, weight_store.salt(SALT_SOURCE, commitment), "test", None)
    finally:
        weight_store.geometry = geometry


def wipe_params(labels: int, k: int, limit_ns: int) -> sw.WipeParams:
    return sw.WipeParams(labels, k, 1, limit_ns, (("gpu", labels * sw.LABEL_BYTES),))


def counter() -> Any:
    """A clock that counts its readings, for a store's own timings in a test."""
    return itertools.count().__next__


def config(spec: loop.Hosted, params: Mapping[str, Any]) -> dict[str, Any]:
    return {"protocol": spec.id, "params": {"params": dict(params)},
            "party": [{"name": p, "machine": "local"} for p in spec.parties]}


def prover_programs(kind: str, doc: Mapping[str, Any]) -> dict[str, Any]:
    """The prover's device functions in the spec `kind` over its real store, from `child`'s document."""
    if kind == "wipe":
        return wipe_device.programs(wipe_store.StoreProver(wipe_params(*doc["wipe"]), wipe_store.HostMemory(),
                                                           clock=counter()))
    held = pickle.loads(Path(doc["store"]).read_bytes())
    if kind == "pous":
        return period_device.programs(held)
    from verity.protocols.accounting.memory.poub.prover import p2_device
    return p2_device.programs(held, bytes.fromhex(doc["node"]), spot=doc["spot"])


def child(path: Path, kind: str, given: bytes, *, store: weight_store.Store | None = None, node: bytes = b"",
          spot: int = 16, wipe: tuple[int, int, int] | None = None) -> dict[str, Any]:
    """`verity.runtime.process`'s spec for the prover of the spec `kind` in a process of its own, its store pickled
    beside `path`, the device's data, which names it."""
    doc: dict[str, Any] = {"kind": kind, "given": given.hex(), "node": node.hex(), "spot": spot, "wipe": wipe}
    if store is not None:
        doc["store"] = str(path.with_suffix(".store"))
        Path(doc["store"]).write_bytes(pickle.dumps(store))
    path.write_text(json.dumps(doc))
    here = __name__
    return {"protocol": f"{here}:protocol", "capabilities": f"{here}:capabilities", "device": str(path),
            "path": [str(ROOT)]}


def protocol(configuration: Mapping[str, Any]) -> Any:
    kind = next(k for k in ("pous", "wipe", "p2") if configuration["protocol"] == f"adaptive({spec(k)[2]})")
    return loop.protocol(hosted(kind))


def capabilities(party: str, data: str) -> dict[str, Any]:
    doc = json.loads(Path(data).read_text())
    if party != loop.PROVER:
        return {}
    return {"programs": {spec(doc["kind"])[2]: prover_programs(doc["kind"], doc)},
            "given": bytes.fromhex(doc["given"])}
