"""The challenger as the verifier's device in SPOT over Flock's run with every coin the device's
(`VStar.SpotFlockRun.deviceSpec`): its functions, bytes to bytes, over the challenger of one run: ``coins``, a
level's coins (`coins.ChallengerCoins`), and ``tree`` and ``tree-open``, Flock's coin tree (`remote.RemoteChallenger.tree`,
`tree_open`), answered in the frame the run's order holds the prover to."""
from __future__ import annotations

import json
from collections.abc import Callable

from verity.protocols.proof.spot.verifier.challenger.challenger import LiveRecord
from verity.protocols.proof.spot.verifier.challenger.coins import ChallengerCoins
from verity.protocols.proof.spot.verifier.challenger.remote import RemoteChallenger

COINS = "coins"
TREE = "tree"
OPEN = "tree-open"


def _frame(words: bytes) -> bytes:
    """`FlockRun.coinsFrame`: tag 2, the count of 16-byte words little-endian, the words."""
    return b"\x02" + (len(words) // 16).to_bytes(4, "little") + words


class Device:
    """The functions of the verifier's device over the challenger `challenger` of one run, a level's coins from its
    family `family`. `levels` holds the levels' segments (`ChallengerCoins.segments`), settled once the run's challenger
    closes."""

    def __init__(self, challenger: RemoteChallenger, family: str) -> None:
        self.challenger = challenger
        self.levels = ChallengerCoins(LiveRecord(challenger, family))

    def programs(self) -> dict[str, Callable[[bytes], bytes]]:
        return {TREE: self.tree, OPEN: self.tree_open}

    def coins(self, asked: bytes) -> bytes:
        """The first ``n`` bytes of the family's coins opened after ``after``, the prover's commitment at the level."""
        a = json.loads(asked)
        self.levels.commit(bytes.fromhex(a["after"]))
        return self.levels(a["n"])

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


__all__ = ["COINS", "Device", "OPEN", "TREE"]
