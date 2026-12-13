"""What the memory specs' device tests share: each spec hosted from its Lean package, the adapter's store
(`weight_store.Store`) encoded on the CPU as one run of the setup's spec leaves it (`set_up`) or as an audit holds it
(`held`), and the prover's device in a process of its own (`verity.runtime.process`'s `protocol` and `capabilities`,
the device's data `child`'s)."""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import itertools
import json
import pickle
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from verity.protocols.accounting.memory.pous.prover import period_device, period_prover, weight_store, wipe_device, wipe_store
from verity.protocols.accounting.memory.pous.verifier import period
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop

ROOT = Path(__file__).resolve().parents[5]
MEMORY = ROOT / "verity/protocols/accounting/memory"
SCHEME = "p2-16448/v4"
#: the audit's binding each run's session id is derived from
AUDIT = bytes(range(64))
#: the small point's width and prime, which the CPU encoder takes as it takes the registered ones
SMALL = (period.W, period.C0)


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
    import verity_difftest as D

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


@contextlib.contextmanager
def narrowed(blocks_per_segment: int, width: tuple[int, int] | None = None):
    """`weight_store.geometry` at the registered scheme's point, or at the width and prime `width` (`SMALL`), but
    `blocks_per_segment` blocks a segment, while a store's layout is made."""
    geometry = weight_store.geometry
    narrow = dataclasses.replace(geometry(SCHEME), blocks_per_segment=blocks_per_segment,
                                 **({} if width is None else {"w": width[0], "c0": width[1]}))
    weight_store.geometry = lambda _scheme: narrow
    try:
        yield narrow
    finally:
        weight_store.geometry = geometry


def weights(n: int = 240) -> dict[str, Any]:
    """One small int8 tensor of `n` bytes, the same in every process that builds it."""
    import torch

    return {"a.weight": torch.randint(-128, 128, (n,), dtype=torch.int8, generator=torch.Generator().manual_seed(7))}


def setup_device(tensors: Mapping[str, Any], blocks_per_segment: int,
                 leave: Callable[[weight_store.Store], None] | None = None,
                 width: tuple[int, int] | None = None) -> tuple[weight_store.Setup, bytes]:
    """The adapter's device in the setup's spec over `tensors` (`weight_store.Setup`, `leave` as its own), at the
    registered scheme's point but `blocks_per_segment` blocks a segment (`narrowed`, `width` as its own), and its
    commitment to ``W``."""
    with narrowed(blocks_per_segment, width):
        layout, commitment = weight_store.commit(SCHEME, tensors)
    return weight_store.Setup(layout, tensors, commitment, leave=leave), commitment


def left(path: Path, kept: bytes) -> weight_store.Store:
    """The store a setup's device left pickled at `path`, held to the setup the run's verifier kept, `kept`
    (`weight_store.published_by`)."""
    return weight_store.published_by(pickle.loads(path.read_bytes()), kept)


def set_up(tensors: Mapping[str, Any], blocks_per_segment: int, state: Path | None = None,
           seed: bytes = b"the setup's spec", width: tuple[int, int] | None = None) -> weight_store.Store:
    """The adapter's store one honest run of the setup's spec leaves (`PousVerifier.SetupSpec`, which `pous-setup spec`
    hosts) at the registered scheme's point but `blocks_per_segment` blocks a segment (`narrowed`, `width` as its own):
    ``W`` committed, the salt the verifier flipped after it, ``C*`` encoded on the CPU a segment a message
    (`weight_store.Setup`), and what the verifier published, which its device keeps, in the state directory `state`'s
    kept store where it has one. Refuses unless the verifier accepts."""
    import verity_difftest as D

    from verity.commitments.domains import POUS_P2_SETUP
    from verity.runtime.runner import run

    device, commitment = setup_device(tensors, blocks_per_segment, width=width)
    setup = loop.Hosted.of((str(D.build(spec("pous")[0], "pous-setup")), "spec"), POUS_P2_SETUP)
    kept: dict[str, str] = {}
    r = run(config(setup, device.layout.params.manifest()), setup.parties, "simulated", state,
            protocols={setup.id: loop.protocol(setup)}, seed=seed, authenticate=False,
            capabilities={"prover": {"programs": {setup.id: device.programs()}, "given": commitment},
                          "verifier": {"kept": kept}})
    if r.status != "completed" or r.outcomes["verifier"] != {"outcome": {"bit": True, "reason": None}, "refused": None}:
        raise RuntimeError(f"the setup's run is not accepted: {r.status} {r.outcomes}")
    if state is not None:
        kept = json.loads((state / "verifier" / loop.KEPT).read_text())
    return device.store(bytes.fromhex(kept[setup.id]))


def tensor(data: bytes) -> dict[str, Any]:
    """`data` as one byte tensor, the adapter's input."""
    import torch

    return {"store": torch.frombuffer(bytearray(data), dtype=torch.uint8)}


def held(data: bytes, coins: bytes, point: Any) -> period_prover.EncodedStore:
    """The adapter's store of `data` (`tensor`) as an audit holds it (`Store.held`) at `point`, whose width, prime and
    blocks a segment are the encoder's (`narrowed`): ``C*`` encoded on the CPU under the salt sampled from `coins` after
    the commitment (`weight_store.salt`). `ValueError` where `data` does not lay out at `point`'s parameters."""
    q = point.params
    tensors = tensor(data)
    with narrowed(q.blocks_per_segment, (q.w, q.c0)):
        layout, commitment = weight_store.commit(SCHEME, tensors)
    if layout.params != q:
        raise ValueError(f"{len(data)} bytes lay out at {layout.params}, not at {q}")
    store = weight_store.encode(layout, tensors, commitment, weight_store.salt(coins, commitment), "coins", None)
    return dataclasses.replace(store.held(), point=point)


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
