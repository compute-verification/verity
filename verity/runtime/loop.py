"""A party of a spec as the runtime runs it. The loop is Lean's (`Core.Order.walk`, in
`verity/runtime/lean/Runtime/Build.lean`): `LoopParty` starts the executable that hosts the spec
(`Core.Hosted.main`) once for its part in a run, tells it each message the party sends or receives, asks it for the
party's next move and does what the move says. The executable walks from where the walk stands (`Core.Cursor`, which
moves as the walk of every message held, `Core.Opened.walk`); under `check` (`Hosted.check`, or `CHECK_ALL`) it
also walks every message held at each move, and refuses a move the two differ on. A request and its answer are each one line, which holds hex only of what is short:
bytes over `INLINE` go in a file the line names. It carries the messages, reads the party's clock, flips its coins,
stores what the party keeps and calls its device's functions, by spec id and name. It computes no message and decides
nothing. A message the party sends carries its clock's reading from after the message is computed and leaves at that
reading, before the executable is told of it, so the time its own computing takes is in no deadline it holds another
party to. Where its own next message has an earliest time, its alarm wakes it past that time, an alarm set alone
(`Timer.alone`) where it waits for no other party's message.

`protocol(spec)` is the spec as a run takes it (`ProtocolDef`): its parties by their names in the spec (`prover`,
`verifier`, an attester's own name), each with a clock and coins, a channel between every two, and one message, `Round`:
a round's message, with its run and its place in that run's order. A run's parameters are ``{"params": ...}``, the
spec's own as its executable reads them; a spec's statement is no parameter but the prover's first message
(`Core.Hosted.adaptive`). What a party's machine gives it is `Identity.capabilities`: ``given`` (the prover's input or
what an attester observes, bytes; the prover's in an adaptive spec is `adaptive` of the statement and the rest, and a
list's prover's rest is `frame` of each entry's),
``programs`` (its device's functions, bytes to
bytes, by name under the id of the spec that names them) and ``kept`` (a mapping the party's kept messages are stored
in, by spec id, where it has no state directory). A party with a state directory keeps them there, in ``kept.json``,
from one run to the next.

A party finishes with the run's bit where it is the verifier (refused ``rejected`` for 0), refused ``abort`` where the
loop aborts or a party whose message it waits for has left the run, and with nothing where the run is over for it.

A party may run as its subparties (`Hosted.subparties`, Lean's `Core.Subparties`): each a role of its own, with its
own clock, coins, functions and given bytes, that makes the party's moves in the runs it names. The party's first
subparty has the party's name and makes the rest. The executable says which subparty of a receiver a message goes to
and which of the party's others hold a message, and a subparty tells those of it (`Share`), with its own clock's
reading. A subparty that is refused tells the party's others (`Left`), which finish refused by the same name.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from verity import lean_process
from verity.channel import Body, Int, List, Message, Schema, Str
from verity.party import Action, Finish, Identity, LogEntry, Received, Send, Timer
from verity.protocol import Channel, Manifest, ProtocolDef, Role

PROVER, VERIFIER = "prover", "verifier"
KEPT = "kept.json"
#: the most fresh bytes the coins source gives at once: a message that takes more asks for them in as many requests
MAX_COINS = 1 << 16
#: the most bytes a request's line holds as hex
INLINE = 1 << 16
#: True checks every spec's moves as `Hosted.check` does (`tests/verity/runtime/loop_check.py` sets it)
CHECK_ALL = False


class NoAnswer(RuntimeError):
    """The executable that hosts a spec answered a request with an error."""


#: the most bytes of a message of a spec's run: SPOT's blobs are one
MAX_BODY = 1 << 28


@dataclass(frozen=True)
class Hosted:
    """A spec that the executable `command` hosts: its id and its parties. `max_body` bounds a message, and
    `latency_ms` is each channel's latency in a simulated run. `subparties` are, under a party's name, its
    subparties after the first, by name: the runs each is the party in, a run a place in each order from the
    outermost, or None for every place. `check` has the executable walk every message held at each move as well,
    and refuse a move that differs from the one from where the walk stands. `entries` are the ids of the spec's
    entries where it is a list, in the list's order (`Core.Hosted.entries`), else none."""

    command: tuple[str, ...]
    id: str
    parties: tuple[str, ...]
    max_body: int = MAX_BODY
    latency_ms: int | None = 1
    subparties: Mapping[str, Mapping[str, Sequence[Sequence[int | None]]]] = field(default_factory=dict)
    check: bool = False
    entries: tuple[str, ...] = ()

    def roles(self) -> dict[str, tuple[str, int]]:
        """Each role's party and which of the party's subparties it is: the first has the party's name."""
        return {name: (p, k) for p in self.parties for k, name in enumerate((p, *self.subparties.get(p, {})))}

    @staticmethod
    def of(command: tuple[str, ...], id: str, **kw: Any) -> Hosted:
        """The spec `id` of `command`, with the parties and the entries the executable says it has."""
        requests = "".join(_line({"ask": field, "spec": id}) + "\n" for field in ("parties", "entries"))
        replies = lean_process.run([*command, "serve"], input=requests).stdout.removesuffix("\n").split("\n")
        if len(replies) != 2:
            raise NoAnswer(f"{id}: expected two replies to parties and entries, got {len(replies)}")
        parties, entries = map(_answer, replies)
        return Hosted(tuple(command), id, tuple(parties), entries=tuple(entries), **kw)

    def ask(self, what: str, **request: Any) -> Any:
        return ask(self.command, {"ask": what, "spec": self.id, **request})


def _line(request: Mapping[str, Any]) -> str:
    return json.dumps(request, separators=(",", ":"))


def _answer(line: str) -> Any:
    answer = json.loads(line)
    if isinstance(answer, dict) and "error" in answer:
        raise NoAnswer(answer["error"])
    return answer


def ask(command: tuple[str, ...], request: Mapping[str, Any]) -> Any:
    """One request's answer from a hosting executable, started for it."""
    return _answer(lean_process.run([*command, "serve"], input=_line(request) + "\n").stdout)


class _Opened:
    """A party's part in one run, as one process of the spec's executable holds it (`Core.Opened`)."""

    def __init__(self, spec: Hosted, given: bytes, **opened: Any) -> None:
        self.child = lean_process.Served([*spec.command, "serve"])
        self.files: tempfile.TemporaryDirectory | None = None
        self.ask("open", spec=spec.id, **self._carried("given", given), **opened)

    def ask(self, what: str, **request: Any) -> Any:
        return _answer(self.child.ask(_line({"ask": what, **request})))

    def _carried(self, key: str, data: bytes) -> dict[str, str]:
        """`data` as a request carries it: hex under `key`, or the file of it the request names (``file``). The
        process reads the file before it answers, so one file serves every request."""
        if len(data) <= INLINE:
            return {key: data.hex()}
        (path := self._dir() / "bytes").write_bytes(data)
        return {"file": str(path)}

    def _dir(self) -> Path:
        if self.files is None:
            self.files = tempfile.TemporaryDirectory(prefix="verity-loop-")
        return Path(self.files.name)

    def _writes(self) -> dict[str, Any]:
        """What a request for a move carries so that a send's bytes past `INLINE` come in a file (`Opened.answered`)."""
        return {"write": str(self._dir() / "said"), "inline": INLINE}

    @staticmethod
    def _read(move: Any) -> Any:
        """`move` with a send's bytes under ``data``, read from the file its answer names before another request can
        overwrite it."""
        if move is not None and move["move"] == "send":
            move["data"] = Path(move["file"]).read_bytes() if move.get("file") else bytes.fromhex(move["bytes"])
        return move

    def next(self, **asking: Any) -> Any:
        """The subparty's next move, at what ``asking`` carries (the clock's reading and the fresh bytes)."""
        return self._read(self.ask("next", **asking, **self._writes()))

    def hold(self, entry: Mapping[str, Any], data: bytes, next: Mapping[str, Any] | None = None,
             keep: str | None = None) -> tuple[list[int], Any]:
        """Add the message `entry`, whose bytes are `data`, to what the subparty holds, and where `keep` is a spec's
        id, to what its device stores under it. The answer is the party's other subparties that hold it too, and where
        `next` is what a `next` request carries, the move it would answer after the message is held."""
        carried = self._carried("bytes", data)
        said = self.ask("hold", **({"entry": {**entry, **carried}} if "bytes" in carried
                                   else {"entry": entry, **carried}),
                        **({} if keep is None else {"keep": keep}),
                        **({} if next is None else {"next": {**next, **self._writes()}}))
        return said["share"], self._read(said.get("next"))

    def close(self) -> None:
        self.child.close()
        if self.files is not None:
            self.files.cleanup()


def checked(commitment: bytes, evidence: bytes, blobs: Sequence[bytes] = ()) -> bytes:
    """The prover's input (``given``) in the spec of a protocol whose verifier checks a commitment and evidence, with
    the blobs it reads beside them (`Core.Protocol.checked`, which the protocol's executable hosts under ``spec``)."""
    return frame([commitment, evidence, *blobs])


def outputs(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The statement of a check's spec: what the check's answer publishes (`Core.Protocol.outputs`)."""
    return {"profile": answer["profile"], "public": answer["public"]}


def frame(blobs: Sequence[bytes]) -> bytes:
    """Byte strings as one, each after its length (`Core.Protocol.frame`): the blobs as the one message a spec
    carries them in, and a list's prover's input, each entry's."""
    return b"".join(len(b).to_bytes(8, "big") + b for b in blobs)


def adaptive(statement: Any, given: bytes) -> bytes:
    """The prover's input in a spec whose statement is its first message (`Core.Hosted.adaptive`): the statement, as the
    JSON text the prover says, and then ``given``, the prover's input after it."""
    return frame([json.dumps(statement, separators=(",", ":")).encode(), given])


def manifest(spec: Hosted) -> Manifest:
    of = {r: p for r, (p, _) in spec.roles().items()}
    roles = tuple(Role(r, "developer" if p == PROVER else "auditor", needs=("clock", "coins")) for r, p in of.items())
    channels = tuple(Channel(a, b, ("Share", "Left") if of[a] == of[b] else ("Round",), latency_ms=spec.latency_ms)
                     for a in of for b in of if a != b)
    at = {"run": Str(256, r"(\d+(\.\d+)*)?"), "place": Int()}
    round_ = Schema("Round", 1, "private", at, Body(max=spec.max_body))
    share = Schema("Share", 1, "private", {**at, "sender": Str(64), "receivers": List(Str(64)), "time": Int()},
                   Body(max=spec.max_body))
    left = Schema("Left", 1, "structure", {"refused": Str(64)})
    return Manifest(spec.id, 1, "verity.runtime.loop:PARAMS", roles, channels, (round_, share, left))


PARAMS = {"params": None}
"""The shape of a run's parameters: the spec's parameters, as its executable reads them."""


def protocol(spec: Hosted) -> ProtocolDef:
    return ProtocolDef(manifest(spec), {r: (lambda r=r: LoopParty(spec, r)) for r in spec.roles()})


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
    """The role `role` of `spec`: a party, or one of its subparties."""

    def __init__(self, spec: Hosted, role: str) -> None:
        self.spec, self.role = spec, role
        roles = spec.roles()
        self.party, self.subparty = roles[role]
        #: each role's party, and the role of each subparty of each party
        self.of = {r: p for r, (p, _) in roles.items()}
        self.roles = {at: r for r, at in roles.items()}
        self.others = [r for r, p in self.of.items() if p == self.party and r != role]

    def start(self, params: Mapping[str, Any], identity: Identity) -> list[Action]:
        self.params = params.get("params")
        machine = identity.capabilities
        self.given: bytes = machine.get("given", b"")
        self.programs: Mapping[str, Mapping[str, Any]] = machine.get("programs", {})
        self.kept = _Kept(identity.state, machine.get("kept"))
        self.opened = _Opened(self.spec, self.given, params=self.params, party=self.party,
                                kept=self.kept.held, subparty=self.subparty,
                                subparties={p: list(named.values()) for p, named in self.spec.subparties.items()},
                                **({"check": True} if self.spec.check or CHECK_ALL else {}))
        self.now = 0
        self.coins: bytes | None = None
        #: the fresh bytes the next message takes, 0 when it has asked for none, and those of them it has so far
        self.flipping, self.flipped = 0, b""
        self.alarm: int | None = None
        self.alone = False
        self.asked = self.answered = 0
        #: the peers whose channels have closed
        self.left: set[str] = set()
        #: a computed message that waits for the clock's reading: its move, its bytes, and which reading it waits for
        self.sending: tuple[Mapping[str, Any], bytes, int] | None = None
        #: the next move, where the request that held the last message asked for it
        self.ahead: Mapping[str, Any] | None = None
        return [self._read()]

    def _read(self) -> Action:
        self.asked += 1
        return Send("clock", Message("ClockRead"))

    def on(self, r: Received) -> Iterator[Action]:
        """The party's actions on `r`, each given when it is ready. The process that holds its part ends, and its exit
        is checked, before the party finishes. A subparty that is refused tells the party's others first."""
        for a in self._on(r):
            if isinstance(a, Finish):
                self.opened.close()
                if a.refused is not None:
                    for other in self.others:
                        yield Send(other, Message("Left", {"refused": a.refused}))
            yield a

    def _on(self, r: Received) -> Iterator[Action]:
        m = r.message
        if m.type == "Refused":
            yield Finish({"channel": r.channel, "detail": m.fields["detail"]}, m.fields["name"])
            return
        if m.type == "Closed":
            self.left.add(r.channel)
            yield from self._moves()
            return
        if m.type == "Left":
            yield Finish({"subparty": r.channel}, m.fields["refused"])
            return
        if m.type in ("ClockReading", "ClockTimer"):
            self.now = max(self.now, m.fields["ns"])
            # a wait's move changes only at its wake or on a message, so the timer of a wake a later wait replaced
            # wakes no move
            if m.type == "ClockTimer" and self.alarm is not None and m.fields.get("at", self.alarm + 1) != self.alarm + 1:
                return
            if m.type == "ClockReading":
                self.answered += 1
                if self.sending is not None and self.answered >= self.sending[2]:
                    yield from self._sent()
            yield from self._moves()
            return
        if m.type == "Coins":
            self.flipped += m.body
            if len(self.flipped) < self.flipping:
                yield self._flip()
                return
            self.coins, self.flipping, self.flipped = self.flipped, 0, b""
            yield from self._moves()
            return
        run = [int(n) for n in m.fields["run"].split(".")] if m.fields["run"] else []
        if m.type == "Share":
            _, self.ahead = self.opened.hold(
                {"run": run, **{k: m.fields[k] for k in ("place", "sender", "receivers", "time")}}, m.body,
                self._asking() if self.sending is None else None)
            yield from self._moves()
            return
        if r.at is not None:
            self.now = max(self.now, r.at)
        yield from self._hold({"run": run, "place": m.fields["place"], "sender": self.of[r.channel],
                               "receivers": [self.party], "time": self.now if r.at is None else r.at}, m.body,
                              ahead=r.at is not None)
        if r.at is None:
            yield self._read()
            return
        yield from self._moves()

    def _asking(self) -> dict[str, Any]:
        """What a `next` request carries: the clock's reading and the fresh bytes."""
        return {"now": self.now, "randomness": None if self.coins is None else self.coins.hex()}

    def _hold(self, entry: Mapping[str, Any], data: bytes, ahead: bool = False, keep: str | None = None,
              ) -> list[Action]:
        """Hold a message the subparty sent or received, and tell the party's others that hold it of it. Under
        `ahead`, the same request asks for the next move, which `_moves` takes first: only where nothing the move
        reads changes before it. Where `keep` is a spec's id, the device stores the message under it."""
        head = {**entry, "run": ".".join(map(str, entry["run"]))}
        share, self.ahead = self.opened.hold(entry, data, self._asking() if ahead and self.sending is None else None,
                                             keep)
        return [Send(self.roles[self.party, k], Message("Share", head, data)) for k in share]

    def _made(self, move: Mapping[str, Any], receivers: list[str], data: bytes, ahead: bool = False,
              keep: str | None = None) -> list[Action]:
        return self._hold({"run": move["run"], "place": move["place"], "sender": self.party, "receivers": receivers,
                           "time": self.now}, data, ahead, keep)

    def _gone(self, party: str) -> bool:
        """Every other role of `party` has left the run."""
        roles = [r for r, p in self.of.items() if p == party and r != self.role]
        return bool(roles) and self.left.issuperset(roles)

    def _flip(self) -> Action:
        """The request for the next of the fresh bytes the message takes, at most `MAX_COINS` of them."""
        return Send("coins", Message("CoinsDraw", {"n": min(self.flipping - len(self.flipped), MAX_COINS)}))

    def _sent(self) -> Iterator[Action]:
        """The message that waited for the clock, sent at the reading."""
        assert self.sending is not None
        move, data, _ = self.sending
        self.sending = None
        self.coins = None
        head = {"run": ".".join(map(str, move["run"])), "place": move["place"]}
        for to in move["receivers"]:
            yield Send(self.roles[to, move["to"][to]], Message("Round", head, data))
        if move["kept"]:
            self.kept.put(move["spec"], data)
        yield from self._made(move, move["receivers"], data, ahead=True, keep=move["spec"] if move["kept"] else None)

    def _moves(self) -> list[Action]:
        """The party's moves until it waits on another party, on its device or on nothing more."""
        out: list[Action] = []
        while self.sending is None:
            move, self.ahead = self.ahead or self.opened.next(**self._asking()), None
            kind = move["move"]
            if kind == "send":
                data = move["data"]
                if (name := move["program"]) is not None:
                    if name not in (of := self.programs.get(move["spec"], {})):
                        return [*out, Finish({"spec": move["spec"], "program": name}, "no-program")]
                    data = of[name](data)
                out.append(self._read())
                self.sending = (move, data, self.asked)
            elif kind == "output":
                out.extend(self._made(move, [], b"\x01" if move["bit"] else b"\x00", ahead=True))
                verdict = {"run": move["run"], "bit": move["bit"], "reason": move["reason"]}
                out.append(LogEntry(verdict, "output"))
                if not move["run"]:
                    return [*out, Finish({"bit": move["bit"], "reason": move["reason"]},
                                         None if move["bit"] else "rejected")]
            elif kind == "abort":
                return [*out, Finish({k: move[k] for k in ("run", "place", "reason")}, "abort")]
            elif kind == "flip":
                if not self.flipping:
                    self.flipping = move["bytes"]
                    out.append(self._flip())
                return out
            elif kind == "wait":
                if left := sorted(filter(self._gone, move["senders"])):
                    return [*out, Finish({"left": left}, "abort")]
                alone = not move["senders"]
                # an alarm set alone that has not rung is set again, not alone, once the party waits on a sender: a
                # runtime rings an alone alarm on a virtual clock as soon as nothing is ready
                if self.alone and not alone and move["wake"] != self.alarm and self.now <= self.alarm:
                    self.alone = False
                    out.append(Timer(self.alarm + 1, False))
                if move["wake"] is not None and (move["wake"], alone) != (self.alarm, self.alone):
                    self.alarm, self.alone = move["wake"], alone
                    out.append(Timer(move["wake"] + 1, alone))
                return out
            else:
                return [*out, Finish({"bit": move["bit"]})]
        return out


__all__ = ["Hosted", "LoopParty", "NoAnswer", "PARAMS", "ask", "manifest", "protocol"]
