"""A protocol made of sub-protocols (`composed_example`), run as one: every session in one process, one sub-protocol
alone, the developer's sub-parties each in a process of their own, and replayed; with its placement and the
definitions the interface refuses."""

from __future__ import annotations

import composed_example as C
import deploy_example as X
import pytest

from verity import protocol as M
from verity.channel import Refused
from verity.runtime import sources as S
from verity.runtime.framing import decode
from verity.runtime.runner import run
from verity.runtime.transcript import PartyLog

SEED = b"deploy-core composed example"
SENT = ("handshake-out", "out")


def clocks() -> dict:
    """Each challenger's clock as one that steps 1 us a reading, so its readings are the same wherever it runs."""
    return {p: {"clock": S.VirtualClock(S.VirtualTime(), 1000)} for p in ("first.challenger", "second.challenger")}


def one_process(state, conf=None, **kw):
    return run(conf or C.config(), C.ALL, "simulated", state, protocols=C.PROTOCOLS, keys=X.keys(*C.ALL),
               verify=X.verify, seed=SEED, **kw)


def sent(t: PartyLog) -> list[tuple[str, str, bytes]]:
    return [(e.channel, e.kind, e.data) for e in t if e.dir in SENT]


def challenge(t: PartyLog):
    frame = next(e.data for e in t.on("responder") if e.dir == "out")
    return decode(X.MANIFEST.registry, frame)


def test_one_process_runs_every_session_under_its_own_messages_and_parameters(tmp_path):
    r = one_process(tmp_path)
    assert r.status == "completed", r.outcomes
    assert sorted(r.outcomes) == sorted(C.ALL)
    for s in ("first", "second"):
        assert r.outcomes[f"{s}.responder"] == {"outcome": {"ok": True, "elapsed_ns": 2_000_000}, "refused": None}
    assert r.outcomes["tally.asker"] == {"outcome": {"sum": 7}, "refused": None}
    first, second = (challenge(r.transcripts[f"{s}.challenger"]) for s in ("first", "second"))
    assert (first.fields["deadline_ns"], second.fields["deadline_ns"]) == (5_000_000, 7_000_000)
    assert first.body != second.body, "two sessions of one sub-protocol sample their own coins"
    asked = next(e.data for e in r.transcripts["tally.asker"].on("adder") if e.dir == "out")
    assert decode(C.TALLY_MANIFEST.registry, asked).fields == {"n": 3}
    assert sorted(p.name for p in (tmp_path / "runs/1").glob("*.transcript")) == sorted(f"{p}.transcript" for p in C.ALL)


def test_a_sub_protocol_alone_runs_as_it_does_among_the_others(tmp_path):
    among = one_process(tmp_path / "among")
    both = ["challenger", "responder"]
    alone = run(dict(X.config(), params=C.PARAMS["second"]), both, "simulated", tmp_path / "alone",
                protocols=X.PROTOCOLS, keys=X.keys(*both), verify=X.verify, seed=SEED)
    for p in both:
        assert alone.outcomes[p] == among.outcomes[f"second.{p}"]
        assert ([(e.dir, e.channel, e.kind) for e in alone.transcripts[p]]
                == [(e.dir, e.channel, e.kind) for e in among.transcripts[f"second.{p}"]])


def test_another_placement_sends_the_same_messages(tmp_path):
    """Every sub-party in one process, then the developer's each in a process of its own over TCP: each sub-party sends
    the same frames on the same channels, the handshake's included."""
    one = one_process(tmp_path / "one", sources=clocks())
    split = run(C.config(), C.AUDITOR, "live", tmp_path / "split", protocols=C.PROTOCOLS, keys=X.keys(*C.AUDITOR),
                verify=X.verify, seed=SEED, sources=clocks(), processes={p: C.PROCESS for p in C.DEVELOPER})
    assert (one.status, split.status) == ("completed", "completed"), (one.outcomes, split.outcomes)
    assert split.outcomes == one.outcomes
    for p in C.AUDITOR:
        assert sent(split.transcripts[p]) == sent(one.transcripts[p]), p
    for p in C.DEVELOPER:
        theirs = PartyLog.read(tmp_path / f"split/runs/1/process-{p}/runs/1/{p}.transcript")
        assert sent(theirs) == sent(one.transcripts[p]), p


def test_each_sub_party_replays_from_its_own_transcript(tmp_path):
    r = one_process(tmp_path)
    again = run(C.config(), C.ALL, "replay", None, protocols=C.PROTOCOLS, replay_dir=tmp_path / "runs/1")
    assert (again.status, again.divergence) == ("completed", None)
    assert again.outcomes == r.outcomes
    greedy = M.composed(C.ID, {**C.PROTOCOL.subprotocols, "second": X.protocol(challenger=X.GreedyChallenger)})
    bad = run(C.config(), ["first.challenger", "second.challenger"], "replay", None, protocols={C.ID: greedy},
              replay_dir=tmp_path / "runs/1")
    assert bad.status == "diverged" and bad.outcomes["first.challenger"] == r.outcomes["first.challenger"]


def test_a_party_the_protocol_has_no_session_for_is_refused(tmp_path):
    for name in ("challenger", "third.challenger", "tally.challenger"):
        with pytest.raises(Refused) as e:
            run(C.config(), [name], "simulated", tmp_path, protocols=C.PROTOCOLS, seed=SEED)
        assert e.value.name == "unknown-party"


def test_the_placement_checks_each_session_under_its_own_manifest(tmp_path):
    machines = [{"name": "auditor-box", "owner": "auditor", "provides": ["clock", "coins"]},
                {"name": "gpu-node", "owner": "developer"}]
    link = [{"ends": ["auditor-box", "gpu-node"], "latency_ms": 1}]
    conf = C.config(machine=machines, link=link)
    r = one_process(tmp_path, conf)
    assert r.placement.to_json() == {"mode": "simulated", "unmet": [],
                                     "bindings": {p["name"]: p["machine"] for p in conf["party"]}}
    site = M.site_of(machines, link)
    bound = {p["name"]: p["machine"] for p in conf["party"]}
    assert M.placed(C.PROTOCOL, site, bound).mode == "placed"
    with pytest.raises(Refused) as e:
        M.placed(C.PROTOCOL, site, {**bound, "second.challenger": "gpu-node"})
    assert e.value.name == "principal"
    moved = M.placed(C.PROTOCOL, site, {**bound, "second.challenger": "gpu-node"}, simulated=True)
    assert [n for n, _ in moved.unmet] == ["principal", "needs"] and all(d.startswith("second: ") for _, d in moved.unmet)
    with pytest.raises(Refused) as e:
        M.placed(C.PROTOCOL, site, {k: v for k, v in bound.items() if k != "tally.adder"})
    assert e.value.name == "unbound"
    with pytest.raises(Refused) as e:
        M.placed(C.PROTOCOL, site, {**bound, "third.asker": "auditor-box"})
    assert e.value.name == "unknown-party"


def test_sub_protocols_nest_and_each_chooses_its_own_definition():
    picked = []

    def choose(params):
        picked.append(dict(params))
        return X.protocol(responder=X.NewResponder) if params.get("new") else X.PROTOCOL

    inner = M.composed("verity/example/inner", {"a": M.ProtocolDef(X.MANIFEST, X.PROTOCOL.parties, choose=choose),
                                               "b": C.TALLY})
    outer = M.composed("verity/example/outer", {"x": inner, "y": X.PROTOCOL})
    got = outer.chosen({"x": {"a": {"new": True}, "b": {"n": 1}}, "y": {"new": True}}).subparties()
    assert list(got) == ["x.a.challenger", "x.a.responder", "x.b.asker", "x.b.adder", "y.challenger", "y.responder"]
    assert picked == [{"new": True}]
    assert got["x.a.responder"].protocol.parties["responder"] is X.NewResponder
    assert got["y.responder"].protocol.parties["responder"] is X.Responder
    assert (got["x.b.adder"].sessions, got["x.b.adder"].party, got["x.b.adder"].prefix) == (("x", "b"), "adder", "x.b.")
    assert got["x.b.adder"].params({"x": {"b": {"n": 1}}, "n": 9}) == {"n": 1}
    assert got["y.responder"].params({"x": 3}) == {}


def test_the_halves_of_one_manifest_join():
    auditor = M.ProtocolDef(X.MANIFEST, {"challenger": X.Challenger})
    developer = M.ProtocolDef(X.MANIFEST, {"responder": X.Responder})
    assert (auditor | developer).parties == X.PROTOCOL.parties
    with pytest.raises(ValueError, match="both halves define"):
        auditor | auditor
    with pytest.raises(ValueError, match="not halves of one manifest"):
        auditor | C.TALLY


def test_a_protocol_of_sub_protocols_has_no_party_of_its_own():
    with pytest.raises(ValueError, match="is its sub-protocols"):
        M.ProtocolDef(X.MANIFEST, X.PROTOCOL.parties, subprotocols={"a": C.TALLY})
    with pytest.raises(ValueError, match="without a dot"):
        M.composed("verity/example/dotted", {"a.b": C.TALLY})
    with pytest.raises(ValueError, match="a party's name in a run"):
        M.composed("verity/example/long", {"s" * 32: M.composed("verity/example/in", {"t" * 32: C.TALLY})})
