"""The PoUB-P2 prover's device on the loop over the adapter's store (`weight_store.Store`): `p2_party_prover.programs`
over `bandwidth.Held`, which reads ``C*``'s units where its rows are held."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from verity.protocols.accounting.memory.poub.prover import p2_party_prover
from verity.protocols.accounting.memory.poub.prover.p2_stage import bandwidth


def programs(store: Any, node: bytes, **held: Any) -> dict[str, Callable[[bytes], bytes]]:
    """The device functions of P2's spec (`Poub.P2RunSpec`) over `store`'s rows under `node`, the node setup registered
    it under; `held` goes to `bandwidth.Held` (its chunk and spot sizes)."""
    return p2_party_prover.programs(bandwidth.Held(store, node, **held))


__all__ = ["programs"]
