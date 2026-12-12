"""The prover's side of PoUS's memory-challenger session, on its node: `Prover`, a party of the deployment layer
(`verity.runtime`) over the messages `verity.protocols.accounting.memory.pous.attester.challenger_session` declares, and its runs.

`answer(f, block_bytes, respond)` runs `Prover` over the connection `f` on the session's loop (`challenger_session.run`)
and `Frames`. `session(side, request, respond)` is one session with the challenger's side: `request` sent to the side
(`challenger_session.Side`), each index answered with `respond(index)`, and the side's report back. `PROTOCOL` declares
its one role and `start` how a deployment starts it; the challenger's is `challenger_party.PROTOCOL`'s.

`subprotocol(period_dir, node, out, side_of=...)` is `benchmarks/all_protocols`' subprotocol for space: by default it sets the node's
store up once at `point_for`'s certified point and audits it every period, the coins fresh from the OS. The memory
attester is a party of its own (`challenger_party`) on `period.json`'s `challenger_host`, with its own coins and a key
at S1's deployed parameters (`memory_attester.LMS`) that `onsite.device_key` makes once on that host; the
prover and the verifier run on the node.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO

from verity.channel import Message
from verity.party import Finish, Identity, Received, Send
from verity.protocol import ProtocolDef, Start
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.attester.challenger_session import (
    CHALLENGER,
    MANIFEST,
    ONSITE_GOAL,
    PROVER,
    Frames,
    Polled,
    Side,
    command,
    placement,
    run,
)
from verity.protocols.accounting.memory.pous.prover.period_prover import (
    EncodedStore,
    Session,
    audit,
    records,
    setup_store,
)
from verity.protocols.accounting.memory.pous.verifier.period import (
    SETUP_WORKERS,
    deployment,
    point_for,
    serve,
    unjudged,
)


class Prover:
    """The prover: each index answered with its whole block (`respond`, else its machine's `capabilities["store"]`)
    until the challenger ends the session; it finishes with the frames it answered, the warm-ups among them."""

    def __init__(self, respond: Callable[[int], bytes] | None = None) -> None:
        self.respond = respond

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Any]:
        self.block_bytes, self.answered = params["block_bytes"], 0
        if self.respond is None:
            self.respond = identity.capabilities["store"]
        return []

    def on(self, r: Received) -> list[Any]:
        m = r.message
        if m.type in ("Refused", "Closed"):
            return [Finish(self.answered, m.fields["name"] if m.type == "Refused" else "closed")]
        if m.type == "End":
            return [Finish(self.answered)]
        block = self.respond(m.fields["index"])
        if len(block) != self.block_bytes:
            raise ValueError(f"an answer is the whole {self.block_bytes}-byte block, not {len(block)} bytes")
        self.answered += 1
        return [Send(CHALLENGER, Message("Block", body=block))]


def start(configuration: Mapping[str, Any], bound: Mapping[str, Any], state: Path | None) -> Start:
    """The prover's start on its node (`ProtocolDef.starts`): the session's request
    (`challenger_session.deployed_request`), and its store (`capabilities["store"]`), each index answered with its block
    of the served `C*` on the card (`verity/protocols/accounting/memory/pous/prover/p2/p2_store`)."""
    raise NotImplementedError(ONSITE_GOAL)


PROTOCOL = ProtocolDef(MANIFEST, {PROVER: Prover}, {PROVER: start})


def answer(f: BinaryIO, block_bytes: int, respond: Callable[[int], bytes]) -> int:
    """The prover's side over the connection `f`: `Prover`, each index answered with `respond(index)` until the
    challenger ends the session, the collector paused as on the challenger's side; the frames answered, the warm-ups
    among them."""
    with mc.collector_paused():
        done, _ = run(Prover(respond), {"block_bytes": block_bytes}, Identity(PROVER), f, Frames(), peer=CHALLENGER)
    return done.outcome


def session(side: Side, request: Mapping[str, Any], respond: Callable[[int], bytes]) -> dict[str, Any]:
    """One session with the challenger's side `side` starts: `request` sent, each index answered with `respond`, the
    side's report back, with `rounds`, the timed rounds the prover answered (the frames less the side's warm-ups)."""

    def drive(s: socket.socket) -> int:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return answer(Polled(s), request["block_bytes"], respond)

    out, rounds = side.talk(request, drive)
    return out | {"rounds": rounds - out.get("warmups", 0)}


def subprotocol(period_dir: Path, node: str, out: Path, *, side_of: Callable[..., Side],
        session: Session) -> dict[str, Any]:
    """Space's subprotocol (`subprotocol(period_dir, node, out, side_of=...) -> answer`). The node's store is set up
    once, at the smallest point P2's certificates cover (`point_for`): `W` is the node's records at its first period
    (`records`, the auditor's ledger in them cut to the entries their window cites), encoded in up to `SETUP_WORKERS`
    processes and kept beside the periods (`pous-store`), and every period audits it with fresh coins, so an accepted
    period certifies `s_bits > 0` at the certificate's `eps`. The memory attester is a party of its own on `period.json`'s `challenger_host` (`side_of(period, node, key, local)`,
    which the caller that starts the run hands in, the runtime's `Side.of`; on this node by default, a process whose key
    and session log are beside the periods) and the prover is here, answering it in `session`
    (`challenger_prover.session`, which the caller hands in too). With `pous-run-protocol` and `pous-setup` among the
    period's tools, the Lean verifier answers alone; without `pous-run-protocol` the Python's
    reject or undecided stands and its accept is undecided (`unjudged`). It writes `out/pous.case.json` (onsite's PoUS
    case), `out/pous.json` and, in a period that set a store up, `out/pous-setup.case.json`. Which host ran each party,
    whether `trusted-device`'s premise holds for the session's key (`challenger_session.placement`, under
    `period.json`'s `deployment`), and that setup was checked by the developer, not the auditor
    (`challenger_session.SETUP`), go in `pous.json` and in an accepted answer's profile (`placement`)."""
    doc = json.loads((Path(period_dir) / "period.json").read_text())
    tools = doc.get("tools") or {}
    workers = min(SETUP_WORKERS, len(os.sched_getaffinity(0)))
    party = side_of(doc, node, "pous", command(Path(period_dir).parent / "pous-challenger"))
    kept = Path(period_dir).parent / "pous-store"
    t = time.monotonic()
    if not (kept / "store.json").exists():
        store = records(period_dir)
        held = setup_store(store, secrets.token_bytes(64), point_for(len(store)), workers=workers)
        held.save(kept)
        fresh = True
    else:
        held, fresh = EncodedStore.load(kept), False
    setup_s = round(time.monotonic() - t, 2)
    t = time.monotonic()
    period = audit(node, held, secrets.token_bytes(64), party=party, session=session)
    seconds = round(time.monotonic() - t, 2)
    key_sha512 = hashlib.sha512(bytes.fromhex(period.case["params"]["trusted"][0])).hexdigest()
    where = placement(node, party.host, key_sha512, **deployment(doc))
    answer, lean = period.answer, {}
    if "pous-run-protocol" in tools:
        answer = lean["run"] = serve(tools["pous-run-protocol"], [period.case])[0]
    else:
        answer = unjudged(answer)
    if fresh and "pous-setup" in tools:
        lean["setup"] = serve(tools["pous-setup"], [period.setup_case])[0]
        if lean["setup"]["verdict"] != "accept":
            raise RuntimeError(f"pous-setup refused the setup the Python accepted: {lean['setup']}")
    if answer["profile"] is not None:
        answer = answer | {"profile": answer["profile"] | {"placement": where}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "pous.case.json").write_text(json.dumps(period.case, sort_keys=True))
    if fresh:
        (out / "pous-setup.case.json").write_text(json.dumps(period.setup_case, sort_keys=True))
    q = held.point.params
    (out / "pous.json").write_text(json.dumps({
        "answer": answer, "blocks": q.blocks, "eps": str(period.eps), "lean": lean, "placement": where,
        "s_bits": period.public("s_bits"), "seconds": seconds,
        "setup": {"fresh": fresh, "seconds": setup_s if fresh else 0}, "w_bytes": q.w_bytes}, sort_keys=True, indent=1))
    return answer


__all__ = ["PROTOCOL", "Prover", "answer", "session", "start", "subprotocol"]
