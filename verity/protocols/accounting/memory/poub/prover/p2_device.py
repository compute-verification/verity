"""The PoUB-P2 prover's device on the loop over the adapter's store (`weight_store.Store`): `p2_party_prover.programs`
over `bandwidth.Held`, which reads ``C*``'s units where its rows are held."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

from verity.protocols.accounting.memory.poub.prover import p2_party_prover
from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth


def programs(store: Any, node: bytes, **held: Any) -> dict[str, Callable[[bytes], bytes]]:
    """The device functions of P2's spec (`Poub.P2RunSpec`) over `store`'s rows under `node`, the node setup registered
    it under; `held` goes to `bandwidth.Held` (its chunk and spot sizes)."""
    return p2_party_prover.programs(bandwidth.Held(store, node, **held))


def device(role: str, data: str) -> dict[str, Any]:
    """What the PoUB-P2 prover's device gives `role` in a run (a binding's ``device``, called with its ``data``):
    `programs` over the store pickled at the JSON file `data`'s ``store`` under its ``node`` (hex), under the spec's id
    (``id``), and the prover's input where the file holds one (``given``, hex)."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    store = pickle.loads(Path(d["store"]).read_bytes())
    if store.rows.device.type == "cpu":
        # A pass's product on every core delays the timed answers of the specs this machine runs beside it.
        import torch

        torch.set_num_threads(1)
    return {"programs": {d["id"]: programs(store, bytes.fromhex(d["node"]))}, **given}


__all__ = ["device", "programs"]
