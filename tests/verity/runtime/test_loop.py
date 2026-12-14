"""A party of a spec on the runtime (`verity.runtime.loop`): the toy specs of `Examples.Spec`, each party
asking the Lean loop for its moves. One honest run of each is accepted; the messages are the model's (`Core.interaction`)
under the same coins; another placement sends the same messages; a party keeps what the spec says from one run to the
next; a message past its deadline is the receiver's abort, counted from the sender's reading of its clock after it
computed the message before; a message with an earliest time is sent past it, counted from the message it names; and
the process that holds a party's part in a run is refused as a Lean process started
for one request is; and a party run as its subparties sends the messages the party sends, and is refused as one."""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import types

import loop_example as L
import pytest

from verity import lean_process
from verity.channel import Message
from verity.party import Finish, Identity, Received, Timer
from verity.runtime import loop
from verity.runtime import sources as S
from verity.runtime.framing import decode
from verity.runtime.runner import run
from verity.runtime.transcript import PartyLog

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")
SEED = b"verity/runtime/loop tests"


class Sevens(S.SeededCoins):
    """Coins that are all the byte 7, which the model's run is asked for too."""

    def draw(self, n: int) -> bytes:
        return bytes([7]) * n


def one_process(id: str, state=None, conf=None, said: dict | None = None, **kw):
    """One run of `id` in this process, its prover saying ``said["statement"]`` where `said` gives one."""
    spec = L.spec(id)
    return run(conf or L.config(id), spec.parties, "simulated", state, protocols={id: loop.protocol(spec)}, seed=SEED,
               authenticate=False, capabilities={p: L.capabilities(p, id, **(said or {})) for p in spec.parties}, **kw)


def outputs(t: PartyLog) -> list[dict]:
    """The verdicts a party gives in the record: each run's, the outermost last."""
    said = [json.loads(e.data) for e in t if e.dir == "record" and e.kind == "output"]
    return [s for s in said if "run" in s]


def rounds(id: str, party: str, t: PartyLog) -> list[tuple[str, int, str, str, str]]:
    """The rounds' messages `party` sent: each one's run, place, sender, receiver and bytes."""
    registry = loop.manifest(L.spec(id)).registry
    sent = [(e.channel, decode(registry, e.data)) for e in t if e.dir == "out" and e.channel in L.spec(id).parties]
    return sorted((m.fields["run"], m.fields["place"], party, to, m.body.hex()) for to, m in sent)


@pytest.mark.parametrize("id", sorted(L.RUNS))
def test_one_honest_run_of_each_spec_is_accepted(id):
    r = one_process(id)
    assert r.status == "completed", r.outcomes
    assert sorted(r.outcomes) == sorted(L.spec(id).parties)
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}


@pytest.mark.parametrize("id", [L.ECHO, L.AUDITED, L.SAMPLED, L.THREE, L.REC_SAMPLED])
def test_the_runtime_sends_the_messages_of_the_model(id):
    spec = L.spec(id)
    r = one_process(id, sources={p: {"coins": Sevens(b"")} for p in spec.parties})
    model = spec.ask("honest", params=L.RUNS[id][0], given=L.capabilities("prover", id)["given"].hex(),
                     coins=7, fuel=256)
    assert model["bit"] is True and model["refusals"] == []
    want = sorted((".".join(map(str, e["run"])), e["place"], e["sender"], to, e["bytes"])
                  for e in model["log"] for to in e["receivers"])
    got = sorted(m for p in spec.parties for m in rounds(id, p, r.transcripts[p]))
    assert got == want and len(got) > 2


def test_a_message_that_takes_more_coins_than_the_source_gives_at_once_asks_for_them_in_several(monkeypatch):
    """With one byte an answer, each message's fresh bytes come in as many answers: the run still sends the model's."""
    monkeypatch.setattr(loop, "MAX_COINS", 1)
    test_the_runtime_sends_the_messages_of_the_model(L.AUDITED)
    party = loop.LoopParty(L.spec(L.AUDITED), L.MEMORY)
    try:
        party.start({"params": {**L.AUDIT, "deadline": 1_000_000}}, Identity(L.MEMORY))
        party.on(reading(100))
        coin = Received("coins", Message("Coins", body=bytes(1)))
        assert [a.message.fields for a in party.on(relayed(L.DIGESTS, 100))] == [{"n": 1}]
        assert [a.message.fields for a in party.on(coin)] == [{"n": 1}]
        assert kinds(party.on(coin)) == [("clock", "ClockRead")]
    finally:
        party.opened.close()


def test_a_send_s_bytes_past_the_bound_come_in_a_file_and_read_back_the_same(monkeypatch):
    """With no byte inline, every send's bytes come in the file the request names: the run still sends the model's."""
    monkeypatch.setattr(loop, "INLINE", 0)
    test_the_runtime_sends_the_messages_of_the_model(L.ECHO)


def test_another_placement_sends_the_same_messages(tmp_path):
    """Every party of the list in one process, then the prover in a process of its own over TCP: each party sends the
    same rounds."""
    spec = L.spec(L.THREE)
    one = one_process(L.THREE, tmp_path / "one")
    here = [p for p in spec.parties if p != loop.PROVER]
    split = run(L.config(L.THREE), here, "live", tmp_path / "split", protocols={L.THREE: L.PROTOCOL}, seed=SEED,
                authenticate=False, processes={loop.PROVER: L.PROCESS})
    assert (one.status, split.status) == ("completed", "completed"), (one.outcomes, split.outcomes)
    assert split.outcomes == one.outcomes
    for p in here:
        assert rounds(L.THREE, p, split.transcripts[p]) == rounds(L.THREE, p, one.transcripts[p]), p
    theirs = PartyLog.read(tmp_path / f"split/runs/1/process-{loop.PROVER}/runs/1/{loop.PROVER}.transcript")
    assert rounds(L.THREE, loop.PROVER, theirs) == rounds(L.THREE, loop.PROVER, one.transcripts[loop.PROVER])


def test_with_a_party_apart_on_virtual_clocks_an_alarm_set_alone_wakes_its_party(tmp_path):
    """The windowed toy with the verifier in a process of its own over TCP, every clock virtual: the attester waits
    alone for its close, which the verifier waits for on the stream, and its alarm wakes it once nothing is on the
    stream, so the run sends what it sends in one process."""
    spec = L.spec(L.WINDOWED)
    one = one_process(L.WINDOWED)
    here = [p for p in spec.parties if p != loop.VERIFIER]
    child = {"protocol": "loop_example:protocol", "capabilities": "loop_example:capabilities", "device": L.WINDOWED,
             "path": [str(L.HERE)]}
    split = run(L.config(L.WINDOWED), here, "live", tmp_path, protocols={L.WINDOWED: loop.protocol(spec)}, seed=SEED,
                authenticate=False, capabilities={p: L.capabilities(p, L.WINDOWED) for p in here},
                processes={loop.VERIFIER: child})
    assert (one.status, split.status) == ("completed", "completed"), (one.outcomes, split.outcomes)
    assert split.outcomes == one.outcomes
    for p in here:
        assert rounds(L.WINDOWED, p, split.transcripts[p]) == rounds(L.WINDOWED, p, one.transcripts[p]), p


class Scripted:
    """A party's part in a run that gives the moves it is handed, in order."""

    def __init__(self, moves: list[dict]) -> None:
        self.moves = iter(moves)

    def next(self, **asking) -> dict:
        return next(self.moves)

    def close(self) -> None:
        pass


def test_an_alarm_set_alone_is_set_again_not_alone_once_the_party_waits_on_a_sender(monkeypatch):
    """A wait alone until a time, then, a third party's channel having closed, a wait on a sender with no wake: the
    alarm is set again, not alone, so no runtime rings it on a virtual clock while the sender's message is on its way;
    and once only."""
    spec = types.SimpleNamespace(roles=lambda: {p: (p, None) for p in ("verifier", "prover", "gate")}, subparties={},
                                 check=False)
    on_prover = {"move": "wait", "senders": ["prover"], "wake": None}
    waits = [{"move": "wait", "senders": [], "wake": 5}, on_prover, on_prover]
    monkeypatch.setattr(loop, "_Opened", lambda *a, **k: Scripted(waits))
    party = loop.LoopParty(spec, "verifier")
    party.start({}, Identity("verifier"))
    assert list(party.on(Received("clock", Message("ClockReading", {"ns": 0})))) == [Timer(6, True)]
    assert list(party.on(Received("gate", Message("Closed"), at=1))) == [Timer(6, False)]
    assert list(party.on(Received("gate", Message("Closed"), at=2))) == []


def test_a_party_keeps_what_the_spec_says_from_one_run_to_the_next(tmp_path):
    first = one_process(L.COUNTED, tmp_path)
    second = one_process(L.COUNTED, tmp_path, said={"statement": 2})
    again = one_process(L.COUNTED, tmp_path, said={"statement": 2})
    assert [r.outcomes["verifier"]["outcome"]["bit"] for r in (first, second, again)] == [True, True, False]
    assert again.outcomes["verifier"]["refused"] == "rejected"


def test_a_spec_taking_its_parameters_is_refused_by_name_where_they_give_none():
    """`example/sized` at a length its statement's values are not: the verifier refuses its run on the statement by the
    name the function gives, and so the run, and the prover sends nothing but the statement."""
    r = one_process(L.SIZED, conf=L.config(L.SIZED, params=len(L.V) + 1))
    assert outputs(r.transcripts["verifier"]) == [
        {"run": [1], "bit": False, "reason": "sized: the statement is not the parameters' length"},
        {"run": [], "bit": False, "reason": "adaptive: the run on the statement is rejected"}]
    assert r.outcomes["verifier"]["outcome"] == {"bit": False, "reason": "adaptive: the run on the statement is rejected"}
    assert rounds(L.SIZED, "prover", r.transcripts["prover"]) == [
        ("", 0, "prover", "verifier", json.dumps(L.V.hex()).encode().hex())]


def test_a_message_past_its_deadline_is_the_receivers_abort():
    """Each link takes 1 ms, so an answer reaches the attester 2 ms after its challenge, and the deadline is 1 ms: the
    attester's timer wakes it, and it aborts. The prover and the verifier wait for its messages, so each aborts when
    it has left."""
    r = one_process(L.AUDITED, conf=L.config(L.AUDITED, params={**L.AUDIT, "deadline": 1_000_000}))
    assert r.outcomes[L.MEMORY] == {"outcome": {"run": [2], "place": 1, "reason": "message 1: it is past its deadline"},
                                    "refused": "abort"}
    left = {"outcome": {"left": [L.MEMORY]}, "refused": "abort"}
    assert r.outcomes["prover"] == left and r.outcomes["verifier"] == left


def test_a_device_has_its_functions_under_the_spec_s_id():
    """A function of the name the spec gives, which the device has under another spec's id, is not the spec's."""
    spec = L.spec(L.SIGNED)
    r = run(L.config(L.SIGNED), spec.parties, "simulated", None, protocols={L.SIGNED: loop.protocol(spec)}, seed=SEED,
            authenticate=False, capabilities={L.MEMORY: {"programs": {"example/other": {"sign": L.sign}}},
                                              "prover": L.capabilities("prover", L.SIGNED)})
    assert r.outcomes[L.MEMORY] == {"outcome": {"spec": L.SIGNING, "program": "sign"}, "refused": "no-program"}
    assert r.outcomes["verifier"]["refused"] is not None


def reading(ns: int) -> Received:
    return Received("clock", Message("ClockReading", {"ns": ns}))


def relayed(statement, at: int) -> Received:
    """The verifier's relay of the statement the prover said, as it reaches the attester at `at`."""
    said = json.dumps(statement, separators=(",", ":")).encode()
    return Received("verifier", Message("Round", {"run": "", "place": 1}, said), at)


def kinds(actions) -> list[tuple[str, object]]:
    return [("timer", a.at) if isinstance(a, Timer) else ("finish", a.refused) if isinstance(a, Finish) else
            (a.channel, a.message.type) for a in actions]


def test_a_sent_message_carries_the_clock_s_reading_after_it_is_computed():
    """The attester holds the statement at 100, and its clock reads 100 before it computes its challenge and 5 ms after.
    The deadline is 1 ms, and the answer arrives 1 ms after the later reading: it is on time, so the attester goes on
    to its next challenge."""
    spec, later = L.spec(L.AUDITED), 5_000_000
    party = loop.LoopParty(spec, L.MEMORY)
    params = {"params": {**L.AUDIT, "deadline": 1_000_000}}
    try:
        assert kinds(party.start(params, Identity(L.MEMORY))) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(100))) == []
        assert kinds(party.on(relayed(L.DIGESTS, 100))) == [("coins", "CoinsDraw")]
        assert kinds(party.on(Received("coins", Message("Coins", body=bytes(2))))) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(later))) == [("prover", "Round"), ("timer", later + 1_000_000 + 1)]
        answer = Message("Round", {"run": "2", "place": 1}, L.BLOCKS[0])
        assert kinds(party.on(Received("prover", answer, later + 1_000_000))) == [("coins", "CoinsDraw")]
    finally:
        party.opened.close()


def test_a_message_leaves_at_its_reading_before_the_executable_is_told_of_it():
    """The attester gives its challenge as its first action on the reading, having asked its executable nothing since:
    what the executable takes to hold the message and find the next move, in the one request that holds it, is in no
    deadline the attester holds."""
    party = loop.LoopParty(L.spec(L.AUDITED), L.MEMORY)
    try:
        list(party.start({"params": L.AUDIT}, Identity(L.MEMORY)))
        list(party.on(reading(100)))
        list(party.on(relayed(L.DIGESTS, 100)))
        list(party.on(Received("coins", Message("Coins", body=bytes(2)))))
        asked, ask = [], party.opened.ask
        party.opened.ask = lambda what, **request: asked.append(what) or ask(what, **request)
        actions = party.on(reading(100))
        assert kinds([next(actions)]) == [("prover", "Round")] and asked == []
        list(actions)
        assert asked == ["hold"]
    finally:
        party.opened.close()


def test_a_message_with_an_earliest_time_is_sent_past_it_counted_from_the_message_it_names():
    """The attester asks at 100 and again 2 ms later. The second answer is due the window and the deadline after the
    first ask, and the attester's alarm wakes it for its close past the window after the first ask."""
    party, first = loop.LoopParty(L.spec(L.WINDOWED), L.MEMORY), 100
    closes = first + L.WINDOW["window"]

    def answer(place: int, at: int) -> Received:
        return Received("prover", Message("Round", {"run": "", "place": place}, L.V), at)

    try:
        assert kinds(party.start({"params": L.WINDOW}, Identity(L.MEMORY))) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(first))) == [("coins", "CoinsDraw")]
        assert kinds(party.on(Received("coins", Message("Coins", body=bytes(2))))) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(first))) == [("prover", "Round")]
        assert kinds(party.on(answer(1, first + 1_000_000))) == [("coins", "CoinsDraw")]
        assert kinds(party.on(Received("coins", Message("Coins", body=bytes(2))))) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(first + 2_000_000))) == [("prover", "Round"),
                                                               ("timer", closes + L.WINDOW["deadline"] + 1)]
        assert kinds(party.on(answer(3, first + 3_000_000))) == [("timer", closes + 1)]
        woken = Received("clock", Message("ClockTimer", {"ns": closes + 1}))
        assert kinds(party.on(woken)) == [("clock", "ClockRead")]
        assert kinds(party.on(reading(closes + 2))) == [("verifier", "Round"), ("finish", None)]
    finally:
        party.opened.close()


#: the prover in every run that the spec imports
PROOFS = {"prover": {"proofs": [[None]]}}
#: the prover in the list's first entry and in its third, the verifier in the third and in that one's second run, and
#: the attester in the second: the list is the run after the statement and its relay
ENTRIES = {"prover": {"first": [[2, 0]], "third": [[2, 2]]}, "verifier": {"member": [[2, 2, 1]], "family": [[2, 2]]},
           L.MEMORY: {"audit": [[2, 1]]}}


def in_subparties(spec: loop.Hosted, conf=None, **kw):
    """One run of `spec`, each subparty given what its party is."""
    roles = spec.roles()
    conf = {**(conf or L.config(spec.id)), "party": [{"name": r, "machine": "local"} for r in roles]}
    return run(conf, tuple(roles), "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=SEED,
               authenticate=False, capabilities={r: L.capabilities(p, spec.id) for r, (p, _) in roles.items()}, **kw)


def sent(spec: loop.Hosted, role: str, t: PartyLog) -> list[tuple[str, int, str, str, str]]:
    """The rounds' messages the role `role` sent: each one's run, place, sender, receiver and bytes, by party."""
    registry, of = loop.manifest(spec).registry, spec.roles()
    out = [(of[e.channel][0], decode(registry, e.data)) for e in t if e.dir == "out" and e.channel in of]
    return sorted((m.fields["run"], m.fields["place"], of[role][0], to, m.body.hex()) for to, m in out
                  if m.type == "Round")


@pytest.mark.parametrize(("id", "subparties", "runs"), [
    (L.SAMPLED, PROOFS, {"prover": {""}, "proofs": {"2", "3"}, "verifier": {"", "2", "3"}}),
    (L.THREE, ENTRIES, {"prover": {"", "2.1"}, "first": {"2.0"}, "third": {"2.2.0", "2.2.1", "2.2.2"},
                        "verifier": {"", "2.0"}, "member": {"2.2.1"}, "family": {"2.2.0", "2.2.2"}, L.MEMORY: set(),
                        "audit": {"2.1"}})])
def test_a_party_s_subparties_send_the_messages_of_the_party(id, subparties, runs):
    """Each subparty flips its own coins, and the model's party flips the same. `runs` are the runs each sends in."""
    spec = dataclasses.replace(L.spec(id), subparties=subparties)
    r = in_subparties(spec, sources={role: {"coins": Sevens(b"")} for role in spec.roles()})
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    model = spec.ask("honest", params=L.RUNS[id][0], given=L.capabilities("prover", id)["given"].hex(),
                     coins=7, fuel=256)
    want = sorted((".".join(map(str, e["run"])), e["place"], e["sender"], to, e["bytes"])
                  for e in model["log"] for to in e["receivers"])
    by_role = {role: sent(spec, role, r.transcripts[role]) for role in spec.roles()}
    assert sorted(m for ms in by_role.values() for m in ms) == want
    assert {role: {m[0] for m in ms} for role, ms in by_role.items()} == runs


def test_a_subparty_that_is_refused_takes_the_party_s_others_with_it():
    """The attester in the audit aborts on the late answer, as the attester in one piece does. Its first subparty
    finishes refused the same way, and the prover and the verifier see that the attester has left."""
    conf = L.config(L.THREE, params=[None, {**L.AUDIT, "deadline": 1_000_000}, None])
    r = in_subparties(dataclasses.replace(L.spec(L.THREE), subparties={L.MEMORY: {"audit": [[2, 1]]}}), conf)
    assert r.outcomes["audit"] == {"outcome": {"run": [2, 1], "place": 1, "reason": "message 1: it is past its deadline"},
                                   "refused": "abort"}
    assert r.outcomes[L.MEMORY] == {"outcome": {"subparty": "audit"}, "refused": "abort"}
    left = {"outcome": {"left": [L.MEMORY]}, "refused": "abort"}
    assert r.outcomes["prover"] == left and r.outcomes["verifier"] == left


EXAMPLE = "adaptive(verity/example/v0)"
SAMPLED = "verity/example/sampled/v0/live"
ROOT = bytes(32)


def example(id: str) -> loop.Hosted:
    """A spec of the example protocols' (`ProtocolExamples.Example`), which `core-protocol-example spec` hosts."""
    return loop.Hosted.of((str(L.D.build(L.PROTOCOL_EXAMPLES, "core-protocol-example")), "spec"), id, check=True)


def example_run(spec: loop.Hosted, params, prover):
    conf = {"protocol": spec.id, "params": {"params": params},
            "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    return run(conf, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=SEED,
               authenticate=False, capabilities={loop.PROVER: prover})


def test_a_protocol_s_check_is_the_last_round_of_its_spec():
    """The prover says the statement, what the check publishes of a root and the evidence, then sends the two: its
    check is the last round of the run on the statement, whose bit is the run's."""
    spec, good, bad = example(EXAMPLE), b'{"drawn":2,"passed":2}', b'{"drawn":2,"passed":1}'
    case = L.D.canonical({"commitment": ROOT.hex(), "evidence": good.hex(), "params": {"k": 2}})
    answer = json.loads(lean_process.run([spec.command[0], "serve"], input=case + "\n").stdout)
    assert answer["verdict"] == "accept"
    accepted = example_run(spec, {"k": 2}, {"given": loop.adaptive(loop.outputs(answer), loop.checked(ROOT, good))})
    assert accepted.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    refused = example_run(spec, {"k": 2}, {"given": loop.adaptive(loop.outputs(answer), loop.checked(ROOT, bad))})
    assert outputs(refused.transcripts["verifier"])[-2] == {
        "run": [1], "bit": False, "reason": "verity/example/v0: reject: 1 of 2 sampled proof blocks failed"}
    assert refused.outcomes["verifier"] == {
        "outcome": {"bit": False, "reason": "adaptive: the run on the statement is rejected"}, "refused": "rejected"}
    other = example_run(spec, {"k": 2}, {"given": loop.adaptive({"profile": answer["profile"], "public": {"passed": 3}},
                                                              loop.checked(ROOT, good))})
    assert other.outcomes["verifier"]["outcome"]["bit"] is False


def test_a_live_check_s_coins_are_the_verifier_s_flipped_after_the_commitment():
    """The verifier flips its coin once it holds the root, and the prover's program answers that coin. Evidence made
    for the coin 0 passes only where the verifier flips a coin of the same unit."""
    spec, seen = example(SAMPLED), []

    def evidence(coins: bytes) -> bytes:
        seen.append(coins)
        return json.dumps({"coins": coins.hex(), "passed": 1, "unit": coins[0] % 3}, separators=(",", ":")).encode()

    r = example_run(spec, {"units": 3}, {"given": ROOT, "programs": {spec.id: {"evidence": evidence}}})
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    assert len(seen) == 1 and len(seen[0]) == 1
    fixed = example_run(spec, {"units": 3},
                        {"given": ROOT, "programs": {spec.id: {"evidence": lambda _: evidence(b"\0")}}})
    assert fixed.outcomes["verifier"]["outcome"]["bit"] is (seen[0][0] % 3 == 0)


PANIC_LINE = "PANIC at Core.build Runtime.Build:1:2: index out of bounds"


def served(tmp_path, body: str) -> lean_process.Served:
    exe = tmp_path / "fake-lean"
    exe.write_text(f"#!{sys.executable}\nimport sys\n{body}")
    exe.chmod(0o755)
    return lean_process.Served([str(exe)])


def test_a_kept_process_answers_each_line_and_ends_at_close(tmp_path):
    child = served(tmp_path, "for line in sys.stdin:\n    print(line.strip() + '!', flush=True)\n")
    assert [child.ask("a"), child.ask("b")] == ["a!\n", "b!\n"]
    child.close()
    child.close()


def test_a_kept_process_s_answer_beside_a_panic_is_refused_by_name(tmp_path):
    child = served(tmp_path, f"for line in sys.stdin:\n    print({PANIC_LINE!r}, file=sys.stderr, flush=True)\n"
                             "    print('{}', flush=True)\n")
    with pytest.raises(lean_process.LeanPanic) as e:
        child.ask("{}")
    assert str(e.value) == f"{lean_process.LEAN_PANIC}: {PANIC_LINE}"


def test_a_kept_process_that_ends_in_place_of_an_answer_is_refused(tmp_path):
    child = served(tmp_path, "sys.stdin.readline()\n")
    with pytest.raises(lean_process.LeanExit, match="it ended in place of an answer"):
        child.ask("{}")
    aborted = served(tmp_path, "sys.stdin.readline()\nsys.exit(134)\n")
    with pytest.raises(lean_process.LeanExit, match=r"status 134 \(abort\)"):
        aborted.ask("{}")


def test_a_kept_process_that_ends_at_another_status_is_refused_at_close(tmp_path):
    child = served(tmp_path, "for line in sys.stdin:\n    print('{}', flush=True)\nsys.exit(3)\n")
    assert child.ask("{}") == "{}\n"
    with pytest.raises(lean_process.LeanExit, match="status 3"):
        child.close()


def test_a_party_s_process_has_ended_once_the_party_finishes(monkeypatch):
    kept = []
    start = lean_process.Served.__init__

    def started(self, *a, **kw):
        start(self, *a, **kw)
        kept.append(self)

    monkeypatch.setattr(lean_process.Served, "__init__", started)
    r = one_process(L.ECHO)
    assert r.status == "completed" and len(kept) == len(L.spec(L.ECHO).parties)
    assert [child._p.returncode for child in kept] == [0] * len(kept)

