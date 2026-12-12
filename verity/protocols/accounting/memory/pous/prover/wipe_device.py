"""The wipe prover's device on the loop over a node's memory (`wipe_store.StoreProver` on a `wipe_store.Memory`):
the functions `wipe_prover.programs` gives, the fill kept in that memory."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from verity.protocols.accounting.memory.pous.prover import wipe_store


def programs(store: wipe_store.StoreProver) -> dict[str, Callable[[bytes], bytes]]:
    """The device functions of the wipe's spec (`MemoryAttester.WipeSpec`) over `store`, gated here unless it was
    (a store that doesn't keep its gate's labels raises before the run): ``ack`` keeps the fill and gives one byte
    only once it is in the store (`StoreProver.sync`); ``label`` reads the label the 8-byte index names from it, and
    gives nothing for no index (a read after a late one)."""
    if store.gated is None:
        store.gate()

    def ack(fill: bytes) -> bytes:
        store.receive(0, fill)
        store.sync()
        return b"\x01"

    return {"ack": ack, "label": lambda index: store.answer([int.from_bytes(index, "big")]) if index else b""}


def device(role: str, data: str) -> dict[str, Any]:
    """What the wipe prover's device gives `role` in a run (a binding's ``device``, called with its ``data``): `programs`
    over a `wipe_store.StoreProver` on host memory at the JSON file `data`'s wipe parameters (`wipe_store.params_of`),
    under the spec's id (``id``), and the prover's input where the file holds one (``given``, hex)."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    store = wipe_store.StoreProver(wipe_store.params_of(d), wipe_store.HostMemory())
    return {"programs": {d["id"]: programs(store)}, **given}


__all__ = ["device", "programs"]
