"""The memory entries' prover devices for a list's run, each over its real store on the prover's host: a binding names
`capabilities` as a role's device, and the memory attester's role binds `loop_device.device`."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any


def programs(d: dict[str, Any]) -> dict[str, Any]:
    """The device functions of the spec `d` names (``kind``): PoUS's (`period_device`) and PoUB-P2's (`p2_device`,
    under ``node``, hex) over the pickled `weight_store.Store` at ``store``, or the wipe's (`wipe_device`) over a
    `wipe_store.StoreProver` on host memory at ``wipe``'s parameters (``labels``, ``k``, ``limit_ns``, ``tiers``)."""
    if d["kind"] == "wipe":
        from verity.protocols.accounting.memory.pous.prover import wipe_device, wipe_store
        from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw

        w = d["wipe"]
        params = sw.WipeParams(w["labels"], w["k"], 1, w["limit_ns"], tuple((t, b) for t, b in w["tiers"]))
        return wipe_device.programs(wipe_store.StoreProver(params, wipe_store.HostMemory()))
    store = pickle.loads(Path(d["store"]).read_bytes())
    if d["kind"] == "pous":
        from verity.protocols.accounting.memory.pous.prover import period_device

        return period_device.programs(store)
    from verity.protocols.accounting.memory.poub.prover import p2_device

    return p2_device.programs(store, bytes.fromhex(d["node"]))


def capabilities(role: str, data: str) -> dict[str, Any]:
    """What the device gives `role`: from the JSON file `data`, the programs under the spec's id (``id``) and the
    prover's input, where the file holds one (``given``, hex), since a subparty is given its party's whole input."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    return {"programs": {d["id"]: programs(d)}, **given}
