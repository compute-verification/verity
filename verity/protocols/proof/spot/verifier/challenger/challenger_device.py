"""The challenger as the verifier's device in Flock's run with the device's coin tree (`VStar.FlockRun.deviceSpec`): its
functions ``tree`` and ``tree-open``, bytes to bytes, each one request of a challenger's session
(`remote.RemoteChallenger.tree`, `tree_open`), answered in the frame the run's order holds the prover to."""
from __future__ import annotations

import json
from collections.abc import Callable

from verity.protocols.proof.spot.verifier.challenger.remote import RemoteChallenger

TREE = "tree"
OPEN = "tree-open"


def _frame(words: bytes) -> bytes:
    """`FlockRun.coinsFrame`: tag 2, the count of 16-byte words little-endian, the words."""
    return b"\x02" + (len(words) // 16).to_bytes(4, "little") + words


class Device:
    """The functions of the verifier's device over the challenger's session `challenger`."""

    def __init__(self, challenger: RemoteChallenger) -> None:
        self.challenger = challenger

    def programs(self) -> dict[str, Callable[[bytes], bytes]]:
        return {TREE: self.tree, OPEN: self.tree_open}

    def tree(self, asked: bytes) -> bytes:
        """`Hello`'s answer of the tree the challenger samples of ``{nonce, spec}``: its root, then its key."""
        a = json.loads(asked)
        _, root, key = self.challenger.tree(a["spec"], bytes.fromhex(a["nonce"]))
        return _frame(root + key)

    def tree_open(self, asked: bytes) -> bytes:
        """The challenger's opening of ``{after, n, round, stream, tree}``: its words, each a field element little-endian."""
        a = json.loads(asked)
        _, words = self.challenger.tree_open(bytes.fromhex(a["tree"]), a["stream"], a["round"], a["n"],
                                             bytes.fromhex(a["after"]))
        return _frame(b"".join(w.to_bytes(16, "little") for w in words))


__all__ = ["Device", "OPEN", "TREE"]
