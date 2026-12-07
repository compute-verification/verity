"""A party of a spec on the runtime (`verity.runtime.loop`): the toy specs of `CoreProtocol.SpecExample`, each party
asking the Lean loop for its moves. One honest run of each is accepted; the messages are the model's (`Core.interaction`)
under the same coins; another placement sends the same messages; a party keeps what the spec says from one run to the
next; and a message past its deadline is the receiver's abort."""

from __future__ import annotations

import shutil

import loop_example as L
import pytest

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


def one_process(id: str, state=None, conf=None, **kw):
    spec = L.spec(id)
    return run(conf or L.config(id), spec.parties, "simulated", state, protocols={id: loop.protocol(spec)}, seed=SEED,
               authenticate=False, capabilities={p: L.capabilities(p, id) for p in spec.parties}, **kw)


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


@pytest.mark.parametrize("id", [L.ECHO, L.AUDITED, L.SAMPLED, L.THREE])
def test_the_runtime_sends_the_messages_of_the_model(id):
    spec = L.spec(id)
    r = one_process(id, sources={p: {"coins": Sevens(b"")} for p in spec.parties})
    pp, x, machines = L.RUNS[id]
    model = spec.ask("honest", params=pp, statement=x, given=machines["prover"]["given"].hex(), coins=7, fuel=256)
    assert model["bit"] is True and model["refusals"] == []
    want = sorted((".".join(map(str, e["run"])), e["place"], e["sender"], to, e["bytes"])
                  for e in model["log"] for to in e["receivers"])
    got = sorted(m for p in spec.parties for m in rounds(id, p, r.transcripts[p]))
    assert got == want and len(got) > 2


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


def test_a_party_keeps_what_the_spec_says_from_one_run_to_the_next(tmp_path):
    first = one_process(L.COUNTED, tmp_path)
    second = one_process(L.COUNTED, tmp_path, L.config(L.COUNTED, statement=2))
    again = one_process(L.COUNTED, tmp_path, L.config(L.COUNTED, statement=2))
    assert [r.outcomes["verifier"]["outcome"]["bit"] for r in (first, second, again)] == [True, True, False]
    assert again.outcomes["verifier"]["refused"] == "rejected"


def test_a_message_past_its_deadline_is_the_receivers_abort():
    """Each link takes 1 ms, so an answer reaches the attester 2 ms after its challenge, and the deadline is 1 ms: the
    attester's timer wakes it, and it aborts."""
    r = one_process(L.AUDITED, conf=L.config(L.AUDITED, params={**L.AUDIT, "deadline": 1_000_000}))
    assert r.outcomes[L.MEMORY] == {"outcome": {"run": [], "place": 1, "reason": "message 1: it is past its deadline"},
                                    "refused": "abort"}
    assert r.outcomes["verifier"]["refused"] is not None


def checked_run(evidence: bytes):
    """One run of the example protocol's spec (`Core.Protocol.spec` of `CoreProtocol.Example`, which
    `core-protocol-example spec` hosts): the prover sends a root and `evidence`, and the last round is the check."""
    spec = loop.Hosted.of((str(L.D.build(L.INTERFACE, "core-protocol-example")), "spec"), "verity/example/v0")
    conf = {"protocol": spec.id, "params": {"params": {"k": 2}, "statement": None},
            "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    given = loop.checked(bytes(32), evidence)
    return run(conf, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=SEED,
               authenticate=False, capabilities={loop.PROVER: {"given": given}})


def test_a_protocol_s_check_is_the_last_round_of_its_spec():
    accepted = checked_run(b'{"drawn":2,"passed":2}')
    assert accepted.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    refused = checked_run(b'{"drawn":2,"passed":1}')
    assert refused.outcomes["verifier"] == {
        "outcome": {"bit": False, "reason": "verity/example/v0: reject: 1 of 2 drawn units failed"},
        "refused": "rejected"}

