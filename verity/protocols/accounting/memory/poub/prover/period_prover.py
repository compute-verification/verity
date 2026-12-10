"""PoUB's period (`verity.protocols.accounting.memory.poub.verifier.period`) from the prover's side: `Local`, the prover of a
store in this process; and `run`, which plays every party of the period in one process (the verifier's side,
`period.session`, against `Local`). The prover reads a store in its process's memory, not a remote node's.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence

from verity.protocols.accounting.memory.poub.prover import audit_prover
from verity.protocols.accounting.memory.poub.verifier import audit, codec, receipts
from verity.protocols.accounting.memory.poub.verifier import coins as C
from verity.protocols.accounting.memory.poub.verifier import period as P


class Local:
    """The prover in the verifier's process: `store` packed into blocks (`period.payloads`), committed under salts from
    `entropy`, and read through `cheat` (the honest store when None)."""

    def __init__(self, node: str, store: bytes, *, cheat: Callable[[audit_prover.Store], audit_prover.Store] | None = None,
                 entropy: Callable[[int], bytes] = os.urandom) -> None:
        self.name, self.blocks, self.cheat, self.entropy = node.encode(), P.payloads(store), cheat, entropy
        self.salts = [entropy(receipts.SALT_BYTES) for _ in self.blocks]
        self.made: dict[tuple[int, int], audit_prover.Pass] = {}

    def register(self) -> tuple[int, bytes]:
        return len(self.blocks), audit.payload_tree(self.name, self.blocks, self.salts).commitment.root

    def hold(self, registration: audit.Registration) -> None:
        honest = audit_prover.Store(registration, self.blocks, self.salts)
        self.prover = audit_prover.Prover(self.cheat(honest) if self.cheat else honest, None, entropy=self.entropy)

    def run(self, challenge: C.Released, t: int, i: int, previous: bytes) -> bytes:
        ps = self.prover.run(challenge, i, previous)
        self.made[t, i] = ps
        return ps.root

    def open(self, t: int, draws: Sequence[tuple[int, int]]) -> list[audit.Opening]:
        return [self.prover.open(self.made[t, i], q) for i, q in draws]

    def end(self, commitment: C.LiveCommitment, openings: Sequence[C.LiveOpening]) -> None:
        self.prover.end(commitment, openings)


def run(node: str, store: bytes, coins: bytes, *, windows: int = 2, passes: int = 1, samples: int = audit.SAMPLES,
        window_ns: int = 100_000_000, deadline_ns: int = 500_000_000, codec_: codec.Codec = codec.DEFAULT,
        cheat: Callable[[audit_prover.Store], audit_prover.Store] | None = None, verify: int | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        sleep_until: Callable[[Callable[[], int], int], None] = P._sleep_until,
        entropy: Callable[[int], bytes] = os.urandom) -> P.Run:
    """The period's session on `node` (`period`'s docstring): `store` is what the node keeps, `coins` the verifier's
    live secret for the period. `cheat` turns the honest prover's store into the one it reads, and `verify` stops the
    log after that many windows are verified (None: all), for a period that ends undecided. `clock` is the verifier's in
    ns, and `sleep_until(clock, t)` waits for it to reach t."""
    return P.session(node, Local(node, store, cheat=cheat, entropy=entropy), coins, windows=windows, passes=passes,
                     samples=samples, window_ns=window_ns, deadline_ns=deadline_ns, codec_=codec_, verify=verify,
                     clock=clock, sleep_until=sleep_until)


__all__ = ["Local", "run"]
