"""The prover's side of one PoUS period on one node: the setup and the session with the memory attester, each ending in
the verifier's check (`verity.protocols.accounting.memory.pous.verifier.period`).

`run(node, store, coins, signer=..., log=...)` plays every party in one process, in the protocol's order (`setup_store`
is steps 1 to 3, `audit` steps 4 and 5, so a node's store can be set up once and audited every period):

1. the prover commits to `W`, the node's `store` padded with zeros to the point's payload (`setup.commit`);
2. the verifier samples the salt after the commitment, from its live `coins` (`setup.sample_salt`);
3. the prover encodes `C*` (`P2.encode_segment`), and the verifier decodes it and checks `Dec(C*)` against the commitment
   (`setup.verifier_key_from_encoding`, the public-encoder setup; in Lean `verity/pous/p2/v4/setup`), publishing its root;
4. the memory attester takes its table of `C*` (each block's `memory_attester.block_digest`), samples its `k` indices
   from `coins` under a session id the auditor designates from them, and runs its timed session against the prover's
   answers (`prover`, by default the honest one that holds `C*`), signed under `signer`;
5. the verifier judges the run, setup's acceptance of `C*` publishing exactly the run's commitment (`tie`) and then
   `run.check_at`, and answers in the core interface's canonical form (`period.answer`); the case carries setup's own
   inputs.

Encoding is the cost: two 16,448-bit roots a block, about 3.7 s a block on one core in this pure-Python reference path,
so 16 core-minutes at 256 blocks and 550 core-hours at the deployed `2^19`; `encode` splits it
over processes. The toy's 6,240,150-byte store is 3,039 blocks there, set up in 367 s in 32 processes (3.86 core-seconds
a block). An audit is cheap: about 1.7 s at `2^19` blocks, mostly the table's root.

`records` is the store a node's setup encodes: the period's files, the auditor's ledger in them cut to the entries
their window cites (`cite`).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verity.commitments.identity import canonical_json_bytes
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.verifier import run as R
from verity.protocols.accounting.memory.pous.verifier.period import (
    PROTOCOL,
    SESSION_DOMAIN,
    Run,
    answer,
    case,
    point_json,
    point_of,
    setup_inputs,
)

if TYPE_CHECKING:
    from verity.protocols.accounting.memory.pous.attester import challenger_session

type Prover = Callable[[Sequence[bytes]], Callable[[int], bytes]]
"""The prover's side of the session: from the blocks of `C*` it was sent, its answer to each index."""

type Session = Callable[[challenger_session.Side, Mapping[str, Any], Callable[[int], bytes]], dict[str, Any]]
"""The prover's end of one session with a memory attester of its own (`challenger_prover.session`): the challenger's
side, the request and the prover's answer to each index; the side's report."""


def honest(blocks: Sequence[bytes]) -> Callable[[int], bytes]:
    """The prover that holds every block of `C*`."""
    return lambda i: blocks[i]


@dataclass(frozen=True)
class EncodedStore:
    """What a node's setup leaves: the point, what setup published, `C*` (which the prover keeps), the memory attester's
    table of it, and the setup protocol's case."""

    point: R.Point
    published: R.Setup
    blocks: tuple[bytes, ...]
    digests: bytes
    setup_case: dict[str, Any]

    def save(self, directory: str | os.PathLike) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        (d / "c-star.bin").write_bytes(b"".join(self.blocks))
        (d / "digests.bin").write_bytes(self.digests)
        (d / "setup-case.json").write_text(json.dumps(self.setup_case, sort_keys=True))
        (d / "store.json").write_text(json.dumps({"point": point_json(self.point), "published": self.published.to_json()},
                                                 sort_keys=True))

    @classmethod
    def load(cls, directory: str | os.PathLike) -> EncodedStore:
        d = Path(directory)
        doc = json.loads((d / "store.json").read_text())
        point, data = point_of(doc["point"]), (d / "c-star.bin").read_bytes()
        n = point.params.block_bytes
        return cls(point, R.Setup.from_json(doc["published"]), tuple(data[i:i + n] for i in range(0, len(data), n)),
                   (d / "digests.bin").read_bytes(), json.loads((d / "setup-case.json").read_text()))


def programs(held: EncodedStore) -> dict[str, Callable[[bytes], bytes]]:
    """The prover's device functions in the run's spec (`PousVerifier.RunSpec`), on the store `held` a setup before the
    run left: `block` gives the block of `C*` the index it is handed names, and nothing for no index (a round after a
    late one); `evidence` gives the run's evidence, that setup's among it, around the session it is handed."""
    setup_of = held.setup_case

    def evidence(session: bytes) -> bytes:
        return canonical_json_bytes({"digests": held.digests.hex(), "session": json.loads(session),
                                     "setup": {"commitment": setup_of["commitment"], "evidence": setup_of["evidence"]}})

    return {"block": lambda index: held.blocks[int.from_bytes(index, "big")] if index else b"", "evidence": evidence}


def audit(node: str, held: EncodedStore, coins: bytes, *, signer: mc.Signer | None = None, log: mc.SessionLog | None = None,
          trusted: Collection[bytes] | None = None, schemes: Mapping[str, mc.Verify] = mc.SCHEMES,
          protocol: str = PROTOCOL, prover: Prover = honest, clock: Callable[[], int] = time.perf_counter_ns,
          party: challenger_session.Side | None = None, session: Session | None = None) -> Run:
    """One period's audit of the store `held` on `node` (module docstring, steps 4 and 5): the memory attester's
    session under the id the auditor designates from `coins` and the setup's root, then the run's check and answer, the
    tie on the setup case `held` keeps, which the run's case carries. With `party`, the memory attester is a party of
    its own (`challenger_party`): its side runs where `party` (a `challenger_session.Side`) starts it, with its own
    coins, key and session log, and the prover answers it over a socket in `session` (`challenger_prover.session`, which
    the caller hands in); `signer`, `log` and `clock` are unused, and the verifier's list is by default the key the side
    reports."""
    point, published = held.point, held.published
    q = point.params
    if party is None:
        session_id = mc.coin_session_id(coins, SESSION_DOMAIN, node, published.root)
        tree = mc.CoinTree.draw(coins, session_id, q.blocks, point.k)
        challenger = mc.MemoryAttester(tree, signer, log=log, limit_ns=point.limit_ns, block_bytes=q.block_bytes,
                                         binding=published.root, clock=clock)
        signed = challenger.run(prover(held.blocks))
        session, key = R.ChallengePhaseRecord(signed, challenger.commitment, challenger.openings()), signer.public_key
    else:
        if session is None:
            raise ValueError("a memory attester of its own takes the prover's session (`challenger_prover.session`)")
        got = session(party, mc.request_of(node, point, published.root), prover(held.blocks))
        session_id, key = bytes.fromhex(got["session_id"]), bytes.fromhex(got["public_key"])
        session = R.ChallengePhaseRecord.from_json(got["session"])
    trusted = (key,) if trusted is None else tuple(trusted)
    return Run(answer(point, schemes, trusted, published, held.digests, session, session_id, protocol,
                      setup_inputs=setup_inputs(held.setup_case)),
               case(point, session_id, trusted, published, held.digests, session, held.setup_case), held.setup_case)


__all__ = ["EncodedStore", "Prover", "Session", "audit", "honest", "programs"]
