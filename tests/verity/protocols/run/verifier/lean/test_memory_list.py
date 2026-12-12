"""Onsite's memory accounting as a list on the runtime (`Core.Onsite.memory`, which `onsite spec` hosts): one run each
of PoUS, PoUB-P2 and the wipe, by their own rounds, among the prover, the memory attester and the verifier. The store is
the adapter's (`weight_store.Store`), 9 blocks, as one run of PoUS's setup's spec before the list's leaves it
(`spec_store`), and PoUB-P2's registration is derived from the same setup and point in its parameters, so the root
PoUS's parameters name is the root PoUB's registration names, and the list's statement, which the prover says as the
run's first message, states it once. The prover's devices give the store's functions and the wipe's fill, and the
attester's one signing key at S1's deployed parameters; every other byte is Lean's. One honest run in simulated time is
accepted: each subprotocol's own check accepts its run on the statement of what it publishes, and PoUS's and PoUB's last
rounds hold their cases to the statement's store."""

from __future__ import annotations

import dataclasses
import functools
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import reference as R
import verity_difftest as D

from verity.protocols.accounting.memory.poub.verifier import p2_parties
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import wipe_prover
from verity.protocols.accounting.memory.pous.verifier import period as pous
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

ROOT = Path(__file__).resolve().parents[6]
ID = "verity/onsite/memory/v1"
ATTESTER = "memory"
POUB_TESTS = ROOT / "tests/verity/protocols/accounting/memory/poub/verifier/lean"
#: the wipe's labels, in fill messages of `CHUNK` labels, and its reads
LABELS, CHUNK, READS = 4, 3, 3
#: ns, PoUS's: each link takes 1 ms in a simulated run, so an answer reaches the attester 2 ms after it asked. The
#: wipe's is its period's (`WP.LIMIT_NS`): it has no warm-up, and on real clocks its first read is its slowest
LIMIT_NS = 3_000_000
#: the audit's binding each entry's session id is derived from
AUDIT = bytes(range(64))
#: the adapter's store: its scheme, the node it is registered under, and the blocks a segment and the segments, PoUS's
#: challenges and its warm-ups of the run in one process
SCHEME, NODE = "p2-16448/v4", b"lists/node"
BLOCKS_PER_SEGMENT, SEGMENTS, POUS_K, WARMUPS = 3, 3, 8, 1
#: each entry's name in onsite's list, its spec's id, and its prover's device (a binding's ``module:attr``)
DEVICES = {"space": (pous.PROTOCOL, "verity.protocols.accounting.memory.pous.prover.period_device:device"),
           "bandwidth": (p2_parties.ID, "verity.protocols.accounting.memory.poub.prover.p2_device:device"),
           "wipe": (WP.PROTOCOL, "verity.protocols.accounting.memory.pous.prover.wipe_device:device")}
ATTESTER_DEVICE = "verity.protocols.accounting.memory.pous.attester.loop_device:device"


def spec_store(point: dict, state: Path | None = None, set_up=None):
    """The adapter's store (`weight_store.Store`) of one int8 tensor that fills every block of `point`, a PoUS point
    as a configuration states it, as one run of the setup's spec before the list's leaves it (`loop_devices.set_up`:
    the salt is the verifier's coin, and its device keeps what the setup published, in the state directory `state`
    where it has one). With `set_up`, the run is its caller's: `set_up(tensors, blocks_per_segment)` gives the store
    it left."""
    from verity.protocols.accounting.memory.pous.prover import weight_store

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from tests.verity.protocols.accounting.memory import loop_devices as L

    q = point["params"]
    narrow = weight_store.geometry(SCHEME)
    assert (L.SCHEME, narrow.w, narrow.c0) == (SCHEME, q["w"], q["c0"]), f"{SCHEME} is not at the point {q}"
    n = (q["blocks_per_segment"] * q["segments"] - 1) * narrow.payload_bytes + 1
    store = (set_up or functools.partial(L.set_up, state=state, seed=b"lists/setup"))(L.weights(n), q["blocks_per_segment"])
    store.point = dataclasses.replace(store.point, k=point["k"], limit_ns=point["limit_ns"])
    assert pous.point_json(store.point) == point, f"the store is at {pous.point_json(store.point)}, not {point}"
    return store


@functools.cache
def _store():
    """`spec_store` at the point of the run in one process, set up once in a process."""
    from verity.protocols.accounting.memory.pous.prover import weight_store

    g = weight_store.geometry(SCHEME)
    return spec_store({"k": POUS_K, "limit_ns": LIMIT_NS,
                       "params": {"blocks_per_segment": BLOCKS_PER_SEGMENT, "c0": g.c0, "segments": SEGMENTS, "w": g.w}})


def entries() -> tuple[list[dict], dict[str, dict], str, dict, dict[str, dict], dict[str, dict]]:
    """PoUS's, PoUB-P2's and the wipe's entries on the store a run of the setup's spec left (`_store`) -> each one's
    parameters, in that order; what each one's check publishes, by id; the store's root, hex; what serving made, by its
    name in the statement; and the prover's and the memory attester's programs, by id."""
    from verity.protocols.accounting.memory.poub.prover import p2_device
    from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth as held
    from verity.protocols.accounting.memory.pous.prover import period_device

    T = R.module("p2_party_sessions", POUB_TESTS / "test_p2_party.py")
    bandwidth = R.module("p2_run_spec", POUB_TESTS / "test_p2_run_spec.py")
    store = _store()
    reg, signer = held.Held(store, NODE).registration, T.signer()
    point, setup, trusted = pous.point_json(store.point), store.published().to_json(), [signer.public_key.hex()]
    wipe = sw.WipeParams(LABELS, READS, 1, WP.LIMIT_NS, (("gpu", LABELS * sw.LABEL_BYTES),))
    params = [
        {"audit": AUDIT.hex(), "point": point, "setup": setup, "trusted": trusted, "warmups": WARMUPS},
        {"audit": AUDIT.hex(), "auditor": p2_parties.SESSION, "node": NODE.hex(), "not_before_ns": 0,
         "point": point, "setup": setup, "trusted": trusted},
        {"audit": AUDIT.hex(), "chunk": CHUNK, "fill": LABELS * sw.LABEL_BYTES, "k": READS, "labels": LABELS,
         "limit_ns": WP.LIMIT_NS, "server": T.NODE.hex(), "tiers": [[t, b] for t, b in wipe.tiers], "trusted": trusted}]
    outputs = {pous.PROTOCOL: {"profile": pous.profile(store.point), "public": pous.certify(store.point)},
               p2_parties.ID: bandwidth.statement(reg, p2_parties.SESSION),
               WP.PROTOCOL: {"profile": WP.profile(wipe, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(wipe)}}
    prover = {pous.PROTOCOL: period_device.programs(store), WP.PROTOCOL: wipe_prover.programs(wipe),
              p2_parties.ID: p2_device.programs(store, NODE)}
    path = Path(tempfile.mkdtemp()) / "sessions"
    mc.SessionLog.create(path)
    log = mc.SessionLog(path)
    return params, outputs, store.root.hex(), {}, prover, dict.fromkeys(outputs, mc.programs(signer, log))


def adapter_store(point: dict, path: Path, state: Path | None = None, set_up=None):
    """`spec_store`, pickled at `path` for the devices that load it."""
    import pickle

    store = spec_store(point, state, set_up)
    path.write_bytes(pickle.dumps(store))
    return store


def on_devices(d: Path, tables: dict[str, dict], state: Path | None = None,
               set_up=None) -> tuple[list[dict], dict[str, dict], str]:
    """`entries` on the devices a deployment binds, in `d`, at the configuration's parameters `tables` (by entry id) ->
    each one's parameters, what each one's check publishes, and the store's root, hex. The store is the adapter's,
    set up by a run of the setup's spec (`adapter_store`: in this process with the verifier's state directory `state`,
    or `set_up`'s), and space's and
    bandwidth's ``setup`` is what that run's verifier published; each memory role's device and its data are `d`'s
    ``bindings.json`` (role -> [module:attr, path]):
    a prover role's, its entry's `DEVICES` over the store or host memory, the prover's input not yet in its data; the
    memory attester's roles', `ATTESTER_DEVICE`, each in a device directory of its own (`device_dir`) under a key pinned
    for it, since such a key signs at its one leaf."""
    from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth

    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from tests.verity.protocols.accounting.memory.pous.attester import device_dir as DV

    P2 = R.module("p2_run_spec", POUB_TESTS / "test_p2_run_spec.py")
    d.mkdir(parents=True, exist_ok=True)
    store = adapter_store(tables[pous.PROTOCOL]["point"], d / "store.pickle", state, set_up)
    reg = bandwidth.Held(store, NODE).registration
    keys, bindings = {}, {}
    for e, (id, device) in DEVICES.items():
        role = f"{ATTESTER}-{e}"
        keys[e] = DV.made(d / role / "device", role.encode())
        bindings[role] = [ATTESTER_DEVICE, str(DV.data(d / role / "device.toml", "device", [id], keys[e], party=role))]
    ids = [id for id, _ in DEVICES.values()]
    bindings[ATTESTER] = [ATTESTER_DEVICE, str(DV.data(d / ATTESTER / "device.toml", "device", ids,
                                                       DV.made(d / ATTESTER / "device", ATTESTER.encode())))]
    w, auditor = tables[WP.PROTOCOL], tables[p2_parties.ID]["auditor"]
    wipe = sw.WipeParams(w["labels"], w["k"], 1, w["limit_ns"], tuple((t, b) for t, b in w["tiers"]))
    point, setup = pous.point_json(store.point), store.published().to_json()
    params = [{"audit": AUDIT.hex(), "point": point, "setup": setup, "trusted": [keys["space"].hex()],
               "warmups": tables[pous.PROTOCOL]["warmups"]},
              {"audit": AUDIT.hex(), "auditor": auditor, "node": NODE.hex(), "not_before_ns": 0, "point": point,
               "setup": setup, "trusted": [keys["bandwidth"].hex()]},
              {"audit": AUDIT.hex(), **w, "trusted": [keys["wipe"].hex()]}]
    outputs = {pous.PROTOCOL: {"profile": pous.profile(store.point), "public": pous.certify(store.point)},
               p2_parties.ID: P2.statement(reg, auditor),
               WP.PROTOCOL: {"profile": WP.profile(wipe, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(wipe)}}
    data = {"space": {"store": str(d / "store.pickle")},
            "bandwidth": {"store": str(d / "store.pickle"), "node": NODE.hex()},
            "wipe": {k: w[k] for k in ("labels", "k", "limit_ns", "tiers")}}
    for e, (id, device) in DEVICES.items():
        (path := d / f"prover-{e}.json").write_text(json.dumps({"id": id, **data[e]}))
        bindings[f"prover-{e}"] = [device, str(path)]
    (d / "bindings.json").write_text(json.dumps(bindings))
    return params, outputs, store.root.hex()


def test_one_honest_run_of_the_three_on_one_store_is_accepted() -> None:
    spec = loop.Hosted.of((str(D.build(ROOT / "verity/protocols/onsite/verifier/lean", "onsite")), "spec"), ID)
    params, outputs, store, served, prover, attester = entries()
    said = loop.adaptive({"outputs": outputs, "values": {"store": store}, "served": served},
                       loop.frame([b""] * len(params)))
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
            seed=b"onsite's memory list", authenticate=False,
            capabilities={"prover": {"programs": prover, "given": said},
                          ATTESTER: {"programs": attester}})
    assert spec.parties == ("verifier", "prover", ATTESTER)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    # the three runs are inside the run on the statement, which is after the statement and the verifier's copy of it
    assert sorted((b["run"], b["bit"]) for b in bits) == \
        [([], True), ([2], True), ([2, 0], True), ([2, 1], True), ([2, 2], True)]
