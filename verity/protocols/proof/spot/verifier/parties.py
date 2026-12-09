"""SPOT's parties on the deployment layer (`verity.runtime`), as roles and channels a deployment configuration
declares: the core deployment (`ID`: `MANIFEST`, `PROTOCOL`), which wraps SPOT[Flock] for both composites (remote and
onsite). Its workers are the inference server and the proof server on one machine, proving behind the outer prover,
whose pin the verifier holds. Its verifier composes each block's audit with the composite's other subprotocols.

The network attester is a layer of its own. It stamps each request's release order and bucket at ingress, and SPOT reads
that stamp as a certified input. Neither imports the other (`tests/test_boundaries.py`); they compose only above both.

~~~text
challenger   -> verifier    Challenger {address, pin}
outer prover -> verifier    Firewall {sha512, sessions}: the Lean outer prover every outer proof goes through, one at a
time workers      -> verifier    Registration {block}
verifier     -> challenger  Done
~~~

A party does no I/O: what its machine does is a capability it is given (`Identity.capabilities`), by name.

- the challenger's ``host``, with ``start() -> {"address", "pin"}`` and ``stop()``: the challenger's host on its machine,
  whose coins are its own, never the verifier's or the prover's, answering a session's open and finish at ``address``
  and pinned on main's first-parent commit ``pin``;
- the core deployment's:
  - the workers' ``serve(block) -> bytes``, as the inference server's;
  - the outer prover's ``pin() -> {"sha512", "sessions"}``: the outer prover the prover's sessions run, by its SHA-512;
  - the verifier's ``audit(block, registration, challenger, zk_server) -> (answer, case)``: the block's one-stage audit
    sampled on that challenger's coins, its answer and its case for the product (`COMPOSED`'s, in its one-stage form), or
    None; ``component(block, name) -> (answer, case) | None``, another listed subprotocol's; and ``product(ids, cases,
    digests) -> {"product", "verdict", "reason"}``, the composite of exactly those subprotocols (`Core.Composites.ofIds`:
    remote or onsite).

A capability that can't do its step raises `Unavailable` with its reason, and the party finishes refused by its step's
name with that reason recorded (an audit's or a product's is that block's ``error``). Anything else a capability raises
is a fault of the machine: it leaves the party, and the run fails by name (the runtime's ``party-died``).

The run's parameters are its execution phases (``blocks``) and what its coins are (``coins``: ``simulated`` when the
challenger's host is a machine the prover's parties share, else ``development``, a key made for the session); its
parameters (`params_of`) also list the configuration's subprotocols (``components``: exactly one composite's, by name,
`SUBPROTOCOLS`, `verity.build.COMPOSITES`).

The core deployment's verifier takes block ``i``'s coins only once its registration, the challenger's address and the
outer prover's pin are in, in order of the blocks, so no coin is flipped for a block before its docket (live coins, after
the commitment), and audits the block then. It holds the audit's commitment to the docket it was sent: an accepting audit
of another record rejects. Each block's line is an output entry of the record and the verifier's outcome:

    {"block": I, "coins": C, "components": {NAME: accept|reject|undecided|error|absent}, "product": ID,
     "registration": DIGEST, "verdict": V, "reason": R}

A listed subprotocol with no answer is ``absent``, its case `NO_CASE`, which its own decoders refuse, so the composite
never accepts over it, and an accepting audit of another record has its case withheld from the composite. An audit or a
product that is `Unavailable` is that block's ``error``, never a verdict (an audit's reason a private entry of the
record). The verifier refuses by name a block out of range or registered twice (``schema``, ``out-of-phase``), a second
address or pin (``out-of-phase``), a docket that isn't a JSON object (``schema``), and a peer that leaves before it said
what the verifier waits on (``closed``); it tells the challenger ``Done`` before it finishes, however it finishes, and
the challenger stops its host on ``Done`` or when the verifier leaves.

What stays the machine's (the capabilities above): the serving, the replay and the prover's sessions, the challenger's
host (its LMS key, ledger and pins log) and the Lean verifier; also the records audit that runs the prover's sessions
behind the outer prover on the sampled members and the Lean product over the record. Until the audit's sample, its
witnesses and its proofs are messages of their own (the configuration's ``draw``, ``witness`` and ``proof`` channels),
the verifier and the workers share the machine the block's rows are on.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from verity.commitments import docket_digest as DD
from verity.commitments import domains as DM
from verity.build import COMPOSITES
from verity.protocol import Channel, Manifest, ProtocolDef, Role
from verity.party import Finish, Identity, Received, LogEntry, Send
from verity.channel import Body, Hex, Int, Message, Schema, Str

from verity.commitments.domains import (
    CERTIFIER_PROTOCOL, ONSITE_PROTOCOL, POUB_P2, POUS_P2_RUN, POUW_PROTOCOL, WIPE_PROTOCOL,
)

ID = DM.ONE_STAGE_PROTOCOL
#: SPOT as both composites compose it (`VStar.Recursive.Sampled`): one-stage v2's audit (`ID`'s record, the
#: verdicts the verifier's own run of the proof check) under the ``form`` ``one-stage``; `ID`'s own audit, whose
#: verdicts are the evidence's, and the recursive audit are refused
COMPOSED = "verity/sampled-proofs/v1"
VERSION = 1
CHALLENGER, ZK_SERVER, WORKERS, VERIFIER = "challenger", "firewall", "workers", "verifier"
COMPONENT = "sampled-proofs"
#: each composite's subprotocols, by a configuration's names, and their protocol ids (`Core.Onsite.components`,
#: `Core.Remote.V1.components`): each one's PoUW is Pearl+'s run verdict, onsite's bandwidth is the P2 session on PoUS's
#: store, and both compose SPOT as `COMPOSED`
SUBPROTOCOLS = {
    ONSITE_PROTOCOL: {"bandwidth": POUB_P2, "network-attester": CERTIFIER_PROTOCOL,
                         "inference-only": "verity/inference-only/v0", "pous": POUS_P2_RUN,
                         "pearl-plus": "verity/pouw/pearl-plus/v1", COMPONENT: COMPOSED,
                         "wipe": WIPE_PROTOCOL},
    DM.REMOTE_V1_PROTOCOL: {"inference-only": "verity/inference-only/v0", "pearl-plus": "verity/pouw/pearl-plus/v1",
                            COMPONENT: COMPOSED},
}
#: a configuration's subprotocol names and the protocol id each has outside a composite
IDS = {"bandwidth": POUB_P2, "network-attester": CERTIFIER_PROTOCOL,
       "inference-only": "verity/inference-only/v0", "pearl-plus": "verity/pouw/pearl-plus/v1",
       "pous": POUS_P2_RUN, "pouw": POUW_PROTOCOL, COMPONENT: ID}
#: what a run's coins are (module docstring)
COINS = ("simulated", "development")
#: a listed subprotocol whose party gave no case: its own decoders refuse it
NO_CASE = {"commitment": "", "evidence": "", "params": {}}
ABSENT = "absent"
MAX_BLOCKS = 1 << 16
MAX_REGISTRATION = 1 << 24
CHALLENGER_SCHEMA = Schema("Challenger", 1, "structure", {"address": Str(255), "pin": Str(64, r"[0-9a-f]{40}|[0-9a-f]{64}")})
DONE_SCHEMA = Schema("Done", 1, "structure")
REGISTRATION_SCHEMA = Schema("Registration", 1, "commitment", {"block": Int(0, MAX_BLOCKS - 1)}, Body(max=MAX_REGISTRATION))
MANIFEST = Manifest(
    ID, VERSION, "verity.protocols.proof.spot.verifier.parties:params_of",
    parties=(Role(CHALLENGER, "auditor", needs=("host",)), Role(ZK_SERVER, "developer", needs=("pin",)),
             Role(WORKERS, "developer", needs=("serve",)),
             Role(VERIFIER, "auditor", needs=("audit", "component", "product"))),
    channels=(Channel(CHALLENGER, VERIFIER, ("Challenger",), carries_coins=True),
              Channel(VERIFIER, CHALLENGER, ("Done",)),
              Channel(ZK_SERVER, VERIFIER, ("Firewall",)),
              Channel(WORKERS, VERIFIER, ("Registration",))),
    messages=(CHALLENGER_SCHEMA, DONE_SCHEMA,
              Schema("Firewall", 1, "structure", {"sha512": Hex(64), "sessions": Int(1, 1 << 10)}),
              REGISTRATION_SCHEMA))


def ids_of(names: Sequence[str]) -> dict[str, str]:
    """The protocol id of each of ``names`` in the composite they make (`SUBPROTOCOLS`), or a ValueError."""
    for subs in SUBPROTOCOLS.values():
        if sorted(names) == sorted(subs) and len(set(names)) == len(names):
            return {n: subs[n] for n in names}
    raise ValueError(f"components lists one composite's subprotocols, each once ({COMPOSITES}), not {list(names)}")


def _blocks(blocks: int) -> None:
    if type(blocks) is not int or not 1 <= blocks <= MAX_BLOCKS:
        raise ValueError(f"blocks is an integer in [1, {MAX_BLOCKS}], not {blocks!r}")


def _coins(coins: str) -> None:
    if coins not in COINS:
        raise ValueError(f"coins is one of {COINS}, not {coins!r}")


def params_of(blocks: int, components: Sequence[str], coins: str) -> dict[str, Any]:
    """The core deployment's parameters (module docstring), or a ValueError saying which is wrong."""
    _blocks(blocks)
    listed = list(components)
    ids_of(listed)
    _coins(coins)
    return {"blocks": blocks, "components": listed, "coins": coins}


def _params(params: Mapping[str, Any]) -> dict[str, Any]:
    if set(params) != {"blocks", "components", "coins"}:
        raise ValueError(f"the parameters are blocks, components and coins, not {sorted(params)}")
    return params_of(params["blocks"], params["components"], params["coins"])


class Unavailable(Exception):
    """A capability's machine can't do its step; its message is the reason (module docstring)."""


def _why(e: Unavailable) -> str:
    return str(e)[:2000]


class Challenger:
    """The challenger: its host started, its address told to the verifier, and stopped once the verifier is done."""

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Any]:
        self.host = identity.capabilities["host"]
        try:
            at = self.host.start()
        except Unavailable as e:
            return [Finish({"error": _why(e)}, "host", kind="private")]
        self.at = {"address": at["address"], "pin": at["pin"]}
        return [Send(VERIFIER, Message("Challenger", self.at))]

    def on(self, r: Received) -> list[Any]:
        m = r.message
        self.host.stop()
        if m.type == "Done":
            return [Finish(self.at)]
        return [Finish(self.at, m.fields["name"] if m.type == "Refused" else "closed")]


class ZkServer:
    """The core deployment's outer prover: its pin told to the verifier."""

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Any]:
        try:
            pin = identity.capabilities["pin"]()
        except Unavailable as e:
            return [Finish({"error": _why(e)}, "firewall", kind="private")]
        msg = Message("Firewall", {"sha512": pin["sha512"], "sessions": pin["sessions"]})
        return [Send(VERIFIER, msg), Finish(dict(msg.fields))]

    def on(self, r: Received) -> list[Any]:
        return []


#: a serving party's step: its capability's name, and the party and message type its bytes go to
type Step = tuple[str, str, str]
REGISTER: Step = ("serve", VERIFIER, "Registration")


def _serve(params: Mapping[str, Any], identity: Identity, parse: Callable[[Mapping[str, Any]], dict[str, Any]],
           steps: Sequence[Step]) -> list[Any]:
    """Each execution phase served in order, each of ``steps`` sending its capability's bytes for the block; refused by a
    step's name when its capability is `Unavailable`, and ``schema`` on parameters out of range."""
    try:
        blocks = parse(params)["blocks"]
    except ValueError:
        return [Finish({"served": 0}, "schema")]
    caps, out = identity.capabilities, []
    for i in range(blocks):
        for name, to, kind in steps:
            try:
                raw = bytes(caps[name](i))
            except Unavailable as e:
                return [*out, Finish({"served": i, "error": _why(e)}, name, kind="private")]
            out.append(Send(to, Message(kind, {"block": i}, raw)))
    return [*out, Finish({"served": blocks})]


class Workers:
    """The core deployment's workers: each execution phase served, and its docket sent to the verifier."""

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Any]:
        return _serve(params, identity, _params, [REGISTER])

    def on(self, r: Received) -> list[Any]:
        return []


class _Verifier:
    """A verifier's parameters, the challenger's address and each block's docket held, a refusal by name, an accepting
    audit held to the docket it was sent, and ``Done`` told to the challenger however it finishes (module docstring).
    `Verifier` adds its other messages (`_take`), what it waits on from its other peers (`_said`) and its decisions
    (`_advance`)."""

    def _start(self, params: Mapping[str, Any], parse: Callable[[Mapping[str, Any]], dict[str, Any]]) -> list[Any]:
        self.lines: list[dict[str, Any]] = []
        self.registrations: dict[int, tuple[bytes, dict[str, Any]]] = {}
        self.challenger: dict[str, Any] | None = None
        self.done = False
        try:
            self.params = parse(params)
        except ValueError:
            return self._finish("schema")
        return []

    def on(self, r: Received) -> list[Any]:
        m = r.message
        if m.type == "Refused":
            return self._finish(m.fields["name"])
        if m.type == "Closed":
            if r.channel == CHALLENGER:
                self.done = True
            return [] if self._said(r.channel) else self._finish("closed")
        refused = self._take(m)
        return self._advance() if refused is None else self._finish(refused)

    def _take(self, m: Message) -> str | None:
        """Hold ``m``, or say what it is refused by."""
        if m.type == "Challenger":
            if self.challenger is not None:
                return "out-of-phase"
            self.challenger = dict(m.fields)
            return None
        i = m.fields["block"]
        if i >= self.params["blocks"]:
            return "schema"
        if i in self.registrations:
            return "out-of-phase"
        if isinstance(record := _record(m.body), str):
            return record
        self.registrations[i] = (m.body, record)
        return None

    def _said(self, peer: str) -> bool:
        """Whether ``peer`` sent everything the verifier waits on from it."""
        if peer == WORKERS:
            return len(self.registrations) == self.params["blocks"]
        return self.challenger is not None

    def _advance(self) -> list[Any]:
        raise NotImplementedError

    def _held(self, answer: dict[str, Any], digest: str) -> dict[str, Any]:
        """``answer``, or a rejection when it accepts a commitment other than ``digest``, the docket's."""
        if answer.get("verdict") != "accept":
            return answer
        if answer.get("commitment") != digest:
            return {"verdict": "reject", "commitment": answer.get("commitment"),
                    "reason": "the audit's commitment is not the registration the workers sent"}
        return answer

    def _finish(self, refused: str | None) -> list[Any]:
        out: list[Any] = [] if self.done else [Send(CHALLENGER, Message("Done"))]
        self.done = True
        return [*out, Finish({"verdicts": list(self.lines)}, refused)]


def _record(body: bytes) -> dict[str, Any] | str:
    """A docket's body as its record, or the refusal `schema` when it isn't a JSON object."""
    try:
        record = json.loads(body)
    except ValueError:
        return "schema"
    return record if isinstance(record, dict) else "schema"


def _unavailable(i: int, e: Unavailable) -> LogEntry:
    return LogEntry({"block": i, "audit": "unavailable", "error": _why(e)}, "private")


class Verifier(_Verifier):
    """The core deployment's verifier: each block audited on the challenger's coins behind the outer prover's pin, then
    the composite of the listed subprotocols (module docstring)."""

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Any]:
        self.zk_server: dict[str, Any] | None = None
        caps = identity.capabilities
        self.audit, self.component, self.product = caps["audit"], caps["component"], caps["product"]
        return self._start(params, _params)

    def _take(self, m: Message) -> str | None:
        if m.type != "Firewall":
            return super()._take(m)
        if self.zk_server is not None:
            return "out-of-phase"
        self.zk_server = dict(m.fields)
        return None

    def _said(self, peer: str) -> bool:
        return self.zk_server is not None if peer == ZK_SERVER else super()._said(peer)

    def _advance(self) -> list[Any]:
        out: list[Any] = []
        while (len(self.lines) < self.params["blocks"] and len(self.lines) in self.registrations
               and self.challenger is not None and self.zk_server is not None):
            out += self._decide(len(self.lines))
        if len(self.lines) == self.params["blocks"]:
            out += self._finish(None)
        return out

    def _decide(self, i: int) -> list[LogEntry]:
        """Block ``i``'s line as an output entry, after a private one saying why its audit was unavailable."""
        raw, record = self.registrations[i]
        digest = DD.digest(record)
        out = []
        try:
            answer, case = self.audit(i, raw, dict(self.challenger), dict(self.zk_server))
        except Unavailable as e:
            answer, case = {"verdict": "error"}, None
            out.append(_unavailable(i, e))
        if (held := self._held(answer, digest)) is not answer:
            answer, case = held, None
        status, cases, digests = {}, {}, {}
        ids = ids_of(self.params["components"])
        for c in self.params["components"]:
            got = (answer, case) if c == COMPONENT else self.component(i, c)
            ans, cs = got if got is not None else (None, None)
            status[c] = ABSENT if ans is None else str(ans.get("verdict", "error"))
            cases[ids[c]] = cs or NO_CASE
            digests[ids[c]] = (ans or {}).get("commitment") or ""
        try:
            got = self.product([ids[c] for c in self.params["components"]], cases, digests)
            verdict = {"product": str(got["product"]), "verdict": str(got["verdict"]),
                       "reason": None if got.get("reason") is None else str(got["reason"])}
        except Unavailable as e:
            verdict = {"product": None, "verdict": "error", "reason": _why(e)}
        line = {"block": i, "coins": self.params["coins"], "components": status, "registration": digest, **verdict}
        self.lines.append(line)
        return [*out, LogEntry(line, "output")]


PROTOCOL = ProtocolDef(MANIFEST, {CHALLENGER: Challenger, ZK_SERVER: ZkServer, WORKERS: Workers, VERIFIER: Verifier})


__all__ = ["ABSENT", "CHALLENGER", "COINS", "COMPONENT", "COMPOSED", "ZK_SERVER", "ID", "IDS", "MANIFEST", "NO_CASE",
           "PROTOCOL", "SUBPROTOCOLS", "VERIFIER", "VERSION", "WORKERS", "Challenger", "ZkServer", "Unavailable",
           "Verifier", "Workers", "ids_of", "params_of"]
