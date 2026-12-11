"""The PoUS prover's device on the loop over the adapter's store (`weight_store.Store`): `period_prover.programs` reading
``C*``'s blocks from their device one at a time."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from verity.protocols.accounting.memory.pous.prover import period_prover, weight_store


class _Setup(Mapping[str, Any]):
    """The store's setup case, its ``C*``-framed evidence built from the device's rows on each read and not kept, so
    nothing but the one block asked for is on the host between the evidence and the next run."""

    def __init__(self, store: weight_store.Store) -> None:
        self.store = store

    def __getitem__(self, key: str) -> Any:
        if key == "commitment":
            return (self.store.commitment + self.store.salt).hex()
        return self.store.held().setup_case[key]

    def __iter__(self) -> Iterator[str]:
        return iter(("commitment", "evidence", "params"))

    def __len__(self) -> int:
        return 3


def programs(store: weight_store.Store) -> dict[str, Callable[[bytes], bytes]]:
    """`period_prover.programs` over `store`: ``block`` reads one row of ``C*`` (`weight_store.Blocks`), ``evidence``
    frames the whole of it from the device, as the run's evidence carries it."""
    return period_prover.programs(period_prover.EncodedStore(store.point, store.published(), weight_store.Blocks(store),
                                                             store.digests, _Setup(store)))  # type: ignore[arg-type]


def device(role: str, data: str) -> dict[str, Any]:
    """What the PoUS prover's device gives `role` in a run (a binding's ``device``, called with its ``data``): `programs`
    over the store pickled at the JSON file `data`'s ``store``, under the spec's id (``id``), and the prover's input
    where the file holds one (``given``, hex)."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    return {"programs": {d["id"]: programs(pickle.loads(Path(d["store"]).read_bytes()))}, **given}


__all__ = ["device", "programs"]
