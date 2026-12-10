"""The streamed wipe's prover on its node: `programs` are its device's functions in the wipe's spec, and `start` how a
deployment starts it on its node.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from verity.protocol import Start
from verity.protocols.accounting.memory.pous.attester.challenger_session import ONSITE_GOAL
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw

from . import wipe_store


def programs(params: sw.WipeParams) -> dict[str, Callable[[bytes], bytes]]:
    """The prover's device functions in the wipe's spec (`MemoryAttester.WipeSpec`), over a `wipe_store.Prover` of
    `params`: `ack` keeps the fill it is handed and gives one byte; `label` gives the kept label the 8-byte index it is
    handed names, and nothing for no index (a read after a late one)."""
    store = wipe_store.Prover(params)

    def ack(fill: bytes) -> bytes:
        store.receive(0, fill)
        return b"\x01"

    return {"ack": ack, "label": lambda index: store.answer([int.from_bytes(index, "big")]) if index else b""}


def start(configuration: Mapping[str, Any], bound: Mapping[str, Any], state: Path | None) -> Start:
    """The prover's start on its node: the wipe's request (`wipe_parties.deployed_request`), and its store, a
    `wipe_store.StoreProver` over the node's card memory (`wipe_store.Cuda`, or `Joint` over its tiers)."""
    raise NotImplementedError(ONSITE_GOAL)


__all__ = ["programs", "start"]
