"""A party of a spec as the runtime runs it. The loop is Lean's (`Core.Order.walk`, in
`verity/protocols/interface/CoreProtocol/Build.lean`): `LoopParty` asks the executable that hosts the spec
(`Core.Hosted.main`) for the party's next move, one request a move, and does what the move says. It carries the
messages, reads the party's clock, draws its fresh bytes, stores what the party keeps and calls its device's functions
by name. It computes no message and decides nothing.

`protocol(spec)` is the spec as a run takes it (`ProtocolDef`): its parties by their names in the spec (`prover`,
`verifier`, an attester's own name), each with a clock and coins, a channel between every two, and one message, `Round`:
a round's message, with its run and its place in that run's order. A run's parameters are ``{"params": ..., "statement":
...}``, the spec's own as its executable reads them. What a party's machine gives it is `Identity.capabilities`:
``given`` (the prover's input or what an attester observes, bytes), ``programs`` (its device's functions by name, bytes
to bytes) and ``kept`` (a mapping the party's kept messages are stored in, by spec id, where it has no state directory).
A party with a state directory keeps them there, in ``kept.json``, from one run to the next.

A party finishes with the run's bit where it is the verifier (refused ``rejected`` for 0), refused ``abort`` where the
loop aborts, and with nothing where the run is over for it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verity import lean_process
from verity.channel import Body, Int, Message, Schema, Str
from verity.party import Action, Finish, Identity, LogEntry, Received, Send, Timer
from verity.protocol import Channel, Manifest, ProtocolDef, Role

PROVER, VERIFIER = "prover", "verifier"
KEPT = "kept.json"
#: the most fresh bytes one message draws, which is the most the coins source gives at once
MAX_DRAW = 1 << 16


class NoAnswer(RuntimeError):
    """The executable that hosts a spec answered a request with an error."""


@dataclass(frozen=True)
class Hosted:
    """A spec that the executable `command` hosts: its id and its parties. `max_body` bounds a message, and
    `latency_ms` is each channel's latency in a simulated run."""

    command: tuple[str, ...]
    id: str
    parties: tuple[str, ...]
    max_body: int = 1 << 26
    latency_ms: int | None = 1

    @staticmethod
    def of(command: tuple[str, ...], id: str, **kw: Any) -> Hosted:
        """The spec `id` of `command`, with the parties the executable says it has."""
        return Hosted(tuple(command), id, tuple(ask(command, {"ask": "parties", "spec": id})), **kw)

    def ask(self, what: str, **request: Any) -> Any:
        return ask(self.command, {"ask": what, "spec": self.id, **request})


def ask(command: tuple[str, ...], request: Mapping[str, Any]) -> Any:
    """One request's answer from a hosting executable."""
    line = json.dumps(request, separators=(",", ":"))
    answer = json.loads(lean_process.run([*command, "serve"], input=line + "\n").stdout)
    if isinstance(answer, dict) and "error" in answer:
        raise NoAnswer(answer["error"])
    return answer


def checked(commitment: bytes, evidence: bytes, blobs: Sequence[bytes] = ()) -> bytes:
    """The prover's input (``given``) in the spec of a protocol whose verifier checks a commitment and evidence, with
    the blobs it reads beside them (`Core.Protocol.checked`, which the protocol's executable hosts under ``spec``)."""
    given = {"commitment": commitment.hex(), "evidence": evidence.hex(), "blobs": [b.hex() for b in blobs]}
    return json.dumps(given, separators=(",", ":")).encode()


def outputs(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The statement of a check's spec: what the check's answer publishes (`Core.Protocol.outputs`)."""
    return {"profile": answer["profile"], "public": answer["public"]}


def frame(blobs: Sequence[bytes]) -> bytes:
    """Blobs as the one message a spec carries them in (`Core.Protocol.frame`)."""
    return b"".join(len(b).to_bytes(8, "big") + b for b in blobs)


def manifest(spec: Hosted) -> Manifest:
    roles = tuple(Role(p, "developer" if p == PROVER else "auditor", needs=("clock", "coins")) for p in spec.parties)
    channels = tuple(Channel(a, b, ("Round",), latency_ms=spec.latency_ms)
                     for a in spec.parties for b in spec.parties if a != b)
    round_ = Schema("Round", 1, "private", {"run": Str(256, r"(\d+(\.\d+)*)?"), "place": Int()},
                    Body(max=spec.max_body))
    return Manifest(spec.id, 1, "verity.runtime.loop:PARAMS", roles, channels, (round_,))


PARAMS = {"params": None, "statement": None}
"""The shape of a run's parameters: the spec's parameters and its statement, as its executable reads them."""


def protocol(spec: Hosted) -> ProtocolDef:
    return ProtocolDef(manifest(spec), {p: (lambda p=p: LoopParty(spec, p)) for p in spec.parties})


class _Kept:
    """What a party's device stores between runs, by spec id."""

    def __init__(self, state: Path | None, fallback: Any) -> None:
        self.path = None if state is None else state / KEPT
        self.held = fallback if fallback is not None else {}
        if self.path is not None and self.path.exists():
            self.held = json.loads(self.path.read_text())

    def put(self, id: str, data: bytes) -> None:
        self.held[id] = data.hex()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.held, sort_keys=True))


class LoopParty:
    def __init__(self, spec: Hosted, party: str) -> None:
        self.spec, self.party = spec, party

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Action]:
        self.params, self.statement = params.get("params"), params.get("statement")
        machine = identity.capabilities
        self.given: bytes = machine.get("given", b"")
        self.programs: Mapping[str, Any] = machine.get("programs", {})
        self.kept = _Kept(identity.state, machine.get("kept"))
        self.log: list[dict[str, Any]] = []
        self.now = 0
        self.drawn: bytes | None = None
        self.drawing = False
        self.alarm: int | None = None
        return [Send("clock", Message("ClockRead"))]

    def on(self, r: Received) -> list[Action]:
        m = r.message
        if m.type == "Refused":
            return [Finish({"channel": r.channel, "detail": m.fields["detail"]}, m.fields["name"])]
        if m.type == "Closed":
            return []
        if m.type in ("ClockReading", "ClockTimer"):
            self.now = max(self.now, m.fields["ns"])
            return self._moves()
        if m.type == "Coins":
            self.drawn, self.drawing = m.body, False
            return self._moves()
        run = [int(n) for n in m.fields["run"].split(".")] if m.fields["run"] else []
        self.log.append({"run": run, "place": m.fields["place"], "sender": r.channel, "receivers": [self.party],
                         "bytes": m.body.hex(), "time": self.now if r.at is None else r.at})
        if r.at is None:
            return [Send("clock", Message("ClockRead"))]
        self.now = max(self.now, r.at)
        return self._moves()

    def _hold(self, move: Mapping[str, Any], receivers: list[str], data: bytes) -> None:
        self.log.append({"run": move["run"], "place": move["place"], "sender": self.party, "receivers": receivers,
                         "bytes": data.hex(), "time": self.now})

    def _moves(self) -> list[Action]:
        """The party's moves until it waits on another party, on its device or on nothing more."""
        out: list[Action] = []
        while True:
            move = self.spec.ask("move", params=self.params, statement=self.statement, party=self.party,
                                 given=self.given.hex(), log=self.log, now=self.now,
                                 randomness=None if self.drawn is None else self.drawn.hex(), kept=self.kept.held)
            kind = move["move"]
            if kind == "send":
                data = bytes.fromhex(move["bytes"])
                if (name := move["program"]) is not None:
                    if name not in self.programs:
                        return [*out, Finish({"program": name}, "no-program")]
                    data = self.programs[name](data)
                self._hold(move, move["receivers"], data)
                if move["kept"] is not None:
                    self.kept.put(move["kept"], data)
                self.drawn = None
                head = {"run": ".".join(map(str, move["run"])), "place": move["place"]}
                out += [Send(to, Message("Round", head, data)) for to in move["receivers"]]
            elif kind == "output":
                self._hold(move, [], b"\x01" if move["bit"] else b"\x00")
                verdict = {"run": move["run"], "bit": move["bit"], "reason": move["reason"]}
                out.append(LogEntry(verdict, "output"))
                if not move["run"]:
                    return [*out, Finish({"bit": move["bit"], "reason": move["reason"]},
                                         None if move["bit"] else "rejected")]
            elif kind == "abort":
                return [*out, Finish({k: move[k] for k in ("run", "place", "reason")}, "abort")]
            elif kind == "draw":
                if move["bytes"] > MAX_DRAW:
                    return [*out, Finish({"bytes": move["bytes"]}, "draw")]
                if not self.drawing:
                    self.drawing = True
                    out.append(Send("coins", Message("CoinsDraw", {"n": move["bytes"]})))
                return out
            elif kind == "wait":
                if move["wake"] is not None and move["wake"] != self.alarm:
                    self.alarm = move["wake"]
                    out.append(Timer(move["wake"] + 1))
                return out
            else:
                return [*out, Finish({"bit": move["bit"]})]


__all__ = ["Hosted", "LoopParty", "NoAnswer", "PARAMS", "ask", "manifest", "protocol"]
