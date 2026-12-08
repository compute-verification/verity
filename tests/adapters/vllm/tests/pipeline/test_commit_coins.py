"""The Commit's coins from the auditor device's challenger (`verity_vllm.pipeline.commit_coins`): one
challenge phase a Commit, reserved through the gate before any root, opened on its first run's root of record, and each
run's coins opened after that run's root; the verifier holds them to the one challenge phase the auditor's signed ledger opened
for the Commit's root (`challenger.ledger_head`, `challenger.pinned_session`), run from a commit the host's pins log
records on the verifier's first-parent history of main, ended closed, and to the roots the challenger's signed release log shows it received.

A Commit whose openings come from the challenge phase opened on its own root passes. Refused: openings sampled before their run's
root, a challenge phase opened on another Commit's root, a second challenge phase for the Commit's root, coins held in the Commit's
process, a ledger cut before the challenge phase's end, and a challenge phase read with no pins log or one that doesn't record its
tree, or with no first-parent history of main or one without its pin."""
from __future__ import annotations

import hashlib
import json
import shlex
import socket
import sys
import threading
from types import SimpleNamespace
from typing import Any

import pytest
from verity.commitments.crypto import lms
from verity.protocols.proof.spot.verifier.challenger import challenger as LC
from verity.protocols.proof.spot.verifier.challenger import remote as R
from verity.protocols.proof.spot.verifier.challenger.challenger import CoinError

from tests.protocols import challenger_host as CH
from verity_vllm.commit.challenge import challenge_positions
from verity_vllm.pipeline import commit_coins as CC

PRIVATE, KEY = CH.challenger_key(3, H=5)
GATE = "ssh -i KEY -o IdentitiesOnly=yes research@auditor"
PEER = "vy-nebius-2"


def _root(name: str) -> bytes:
    return hashlib.sha512(name.encode()).digest()


class _Auditor:
    """The challenger gate (`challenger_host.Gate`) and the auditor device's challenger in this process: `run` answers the Commit's
    gate requests (`CC.ChallengerGate`'s argv, one shell word after the command) as the gate's forced command does, refusing a
    second open for a root; an open starts that challenge phase's challenger (withheld, `remote.open_session`, when its
    reserve said ``--withhold``), signed under `KEY` at the gate's next leaves, which the Commit reaches over a socket
    pair. `end` appends the challenge phase's end entry once its client closed it, and `heads`
    writes the ledger (or the lines given) where a verifier reads it."""

    def __init__(self, tmp_path, monkeypatch) -> None:
        self.gate, self.tmp, self._heads = CH.Gate(PRIVATE, KEY), tmp_path, 0
        self.argv: list[list[str]] = []
        self.sessions: dict[str, dict] = {}
        self.client = None
        monkeypatch.setattr(R.RemoteChallenger, "connect", classmethod(lambda cls, at, secret=None: self.client))

    def run(self, argv: list[str]) -> tuple[int, str]:
        self.argv.append(argv)
        words = shlex.split(argv[-1])
        opts = dict(zip(words[1::2], words[2::2]))
        if words[0] == "reserve":
            sid = f"s20261021T1200{len(self.sessions):02d}Z-{len(self.sessions):04x}"
            families = json.loads(opts["--families"])
            withheld: dict[str, Any] = {"withheld": True} if "--withhold" in words else {}
            e = self.gate.reserve(sid, families, scheme=opts["--scheme"], peer=opts["--peer"], **withheld)
            self.sessions[sid] = {"families": families, "scheme": opts["--scheme"], "withhold": bool(withheld)}
            return 0, json.dumps({"session": sid, "seq": e["seq"], "peer": opts["--peer"], "by": "vllm",
                                  "expires_utc": e["body"]["expires_utc"], "period": None, **withheld})
        if words[0] == "open":
            sid, root = opts["--session"], opts["--root"]
            if any(s.get("root") == root for s in self.sessions.values()):
                return 3, json.dumps({"refused": f"root {root[:16]} has a session"})
            answer = self.gate.open(sid, root)
            self._serve(sid, root, self.sessions[sid]["withhold"])
            return 0, json.dumps(answer)
        if words[0] == "status":
            return 0, json.dumps({"session": words[1], "commitment": self.sessions[words[1]]["commitment"]})
        return 3, json.dumps({"refused": f"no verb {words[0]}"})

    def _serve(self, sid: str, root: str, withhold: bool = False) -> None:
        s = self.sessions[sid]
        challenger = LC.LiveChallenger(s["scheme"], 0, [tuple(f) for f in s["families"]],
                                       CH.entropy(len(self.sessions) + 40))
        directory = self.tmp / sid / "out"
        directory.mkdir(parents=True)
        (directory / R.HELLOS).write_text("")
        leaves = [self.gate.take()]

        def sign(m: bytes) -> bytes:
            return lms.sign_at(PRIVATE, leaves.pop() if leaves else self.gate.take(), m).encode()
        session = R.open_session(challenger, KEY, f"{CH.HOST}.{sid}", sign, directory, sid, withhold)
        ours, theirs = socket.socketpair()

        def serve() -> None:
            with ours:
                s["reason"] = R.serve(ours, session, iter(range(1 << 20)).__next__)
        s.update(root=root, directory=directory, commitment=challenger.commitment.root.hex(),
                 thread=threading.Thread(target=serve))
        s["thread"].start()
        self.client = R.RemoteChallenger(theirs)

    def end(self, sid: str) -> None:
        s = self.sessions[sid]
        s["thread"].join()
        assert s["reason"] is None
        self.gate.end(sid, s["directory"])

    def heads(self, lines=None):
        self._heads += 1
        path = self.tmp / f"windows-{self._heads}.jsonl"
        path.write_text("".join(ln + "\n" for ln in (self.gate.lines if lines is None else lines)))
        return [path]


def _options(**kw):
    return SimpleNamespace(**{"challenger_gate": GATE, "challenger_peer": PEER, "replay_challenge": None, **kw})


def _commit(auditor: _Auditor, names: list[str]) -> tuple[list[dict], list[bytes], str]:
    """A Commit of one run per name, each run's root that name's, its coins from its own challenge phase: the runs' coins
    records, their roots and the challenge phase's id, the challenge phase closed and ended in the ledger."""
    coins = CC.of_options(_options(), len(names), gate_run=auditor.run)
    records: list[dict] = []
    roots: list[bytes] = []
    for name in names:
        rc = SimpleNamespace(run_root=_root(name), extra={})
        kw = CC.positions(rc, coins)
        assert kw == {"source": bytes.fromhex(rc.extra["coins"]["keys"][CC.POSITIONS])}
        assert len(challenge_positions(rc.run_root, [8, 8], 4, b"0", **kw)) == 4
        assert CC.identities(rc)["source"] == bytes.fromhex(rc.extra["coins"]["keys"][CC.IDENTITIES])
        chal, rec = CC.replay_challenge(rc, None)
        assert rec == {"source": CC.CHALLENGER, "family": CC.REPLAY, "index": len(records)}
        assert chal == rc.extra["coins"]["keys"][CC.REPLAY]
        records.append(rc.extra["coins"])
        roots.append(rc.run_root)
    assert coins.close() is None
    sid = coins.reserved["session"]
    auditor.end(sid)
    return records, roots, sid


def _reason(auditor, records, roots, sid, heads=None, pins=CH.PINS, main=CH.MAIN):
    published = None if pins is None else [CH.write_pins(auditor.tmp / "pins.jsonl", pins)]
    return CC.reason(records, roots, heads or auditor.heads(), auditor.sessions[sid]["directory"], KEY, pins=published,
                     main=main)


def test_a_commit_whose_openings_come_from_a_session_opened_on_its_own_root_passes(tmp_path, monkeypatch):
    """The challenge phase is reserved through the gate's command before any root, opened on run 0's root of record, and each
    run's coins are its coin of every family, opened after its own root: the verifier finds them the challenger's."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0", "run 1"])
    assert _reason(auditor, records, roots, sid) is None
    assert _reason(auditor, records, roots, sid, pins=None) == (
        f"the Commit's challenger session is not trusted: {LC.NO_PINS}")
    other = LC.pin_line("ab" * 20, "ab" * 20, "2026-10-20T10:00:00Z")
    assert _reason(auditor, records, roots, sid, pins=[other]).startswith(
        "the Commit's challenger session is not trusted: the host's pins log is not the one the open of session "
        f"{sid} sealed")
    assert _reason(auditor, records, roots, sid, main=None) == (
        f"the Commit's challenger session is not trusted: {LC.NO_MAIN}")
    assert _reason(auditor, records, roots, sid, main=CH.MAIN[:1]) == (
        f"the Commit's challenger session is not trusted: {LC.first_parent_reason(sid, CH.PINNED, list(CH.MAIN[:1]))}")
    verbs = [shlex.split(a[-1])[0] for a in auditor.argv]
    assert verbs == ["reserve", "open", "status"] and all(a[:-1] == shlex.split(GATE) for a in auditor.argv)
    assert json.loads(shlex.split(auditor.argv[0][-1])[6]) == CC.families(2)
    assert shlex.split(auditor.argv[1][-1])[4] == roots[0].hex()
    assert [r["index"] for r in records] == [0, 1] and all(r["session"]["session"] == sid for r in records)
    assert "secret" not in records[0]["session"]


def test_openings_drawn_before_their_runs_root_are_refused(tmp_path, monkeypatch):
    """Run 1's coins opened after run 0's root (before run 1's existed), then recorded against run 1's: the release log
    shows the challenger never received run 1's root."""
    auditor = _Auditor(tmp_path, monkeypatch)
    coins = CC.of_options(_options(), 2, gate_run=auditor.run)
    early = [coins.draw(_root("run 0")), coins.draw(_root("run 0"))]
    early[1]["root"] = _root("run 1").hex()
    coins.close()
    auditor.end(coins.reserved["session"])
    why = _reason(auditor, early, [_root("run 0"), _root("run 1")], coins.reserved["session"])
    assert why is not None and "a coin flipped before its run's root" in why


def test_a_session_opened_on_another_commits_root_is_refused(tmp_path, monkeypatch):
    """Commit B carrying Commit A's challenge phase, or A's coins held to B's roots: the ledger opens B's root for B's challenge phase
    only, and A's challenge phase for A's root."""
    auditor = _Auditor(tmp_path, monkeypatch)
    rec_a, roots_a, sid_a = _commit(auditor, ["A 0"])
    rec_b, roots_b, sid_b = _commit(auditor, ["B 0"])
    assert _reason(auditor, rec_b, roots_b, sid_b) is None
    borrowed = [{**rec_b[0], "session": rec_a[0]["session"]}]
    assert _reason(auditor, borrowed, roots_b, sid_b).startswith(f"run 0's coins are session {sid_a}'s")
    assert _reason(auditor, rec_a, roots_b, sid_b).startswith(f"run 0's coins are session {sid_a}'s, opened for root "
                                                              f"{roots_a[0].hex()[:16]}")
    (tmp_path / "alone").mkdir()
    alone = _Auditor(tmp_path / "alone", monkeypatch)
    rec_c, _roots_c, sid_c = _commit(alone, ["C 0"])
    assert _reason(alone, rec_c, roots_b, sid_c) == ("the Commit's challenger session is not trusted: the auditor's "
                                                     "ledger opens no challenger session for this window")


ABSENT = object()
#: what a record may hold where a block is left out: no field, a null, an empty block, or another value that is no block
NO_BLOCK: tuple[object, ...] = (ABSENT, None, {}, "", 0, [])


def _with(record: dict, field: str, value: object) -> dict:
    """`record` with `field` left out (`ABSENT`) or holding `value`."""
    rest = {k: v for k, v in record.items() if k != field}
    return rest if value is ABSENT else {**rest, field: value}


def test_a_coins_record_with_no_session_no_openings_or_no_keys_is_refused_by_name(tmp_path, monkeypatch):
    """A run's coins record is the Commit's own claim. One that leaves out its session, its openings or its keys is refused
    with the reason a record naming another session, opening or key gets, whatever stands in the block's place."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0", "run 1"])
    for value in NO_BLOCK:
        why = {field: _reason(auditor, [records[0], _with(records[1], field, value)], roots, sid)
               for field in ("session", "openings", "keys")}
        assert why == {
            "session": (f"run 1's coins are session None's, opened for root None, not {sid}, the one the auditor's ledger opened for "
                        f"the Commit's root {roots[0].hex()[:16]}"),
            "openings": f"run 1's {CC.FAMILIES[0]} coin: {LC.OPENING_FORM}",
            "keys": f"run 1's {CC.FAMILIES[0]} key is not the coin the challenger opened"}, value
    one_family = {"openings": {CC.FAMILIES[0]: records[1]["openings"][CC.FAMILIES[0]]}, "keys": {CC.FAMILIES[0]: records[1]["keys"][CC.FAMILIES[0]]}}
    assert _reason(auditor, [records[0], records[1] | {"openings": one_family["openings"]}], roots, sid) == (
        f"run 1's {CC.FAMILIES[1]} coin: {LC.OPENING_FORM}")
    assert _reason(auditor, [records[0], records[1] | {"keys": one_family["keys"]}], roots, sid) == (
        f"run 1's {CC.FAMILIES[1]} key is not the coin the challenger opened")


@pytest.mark.parametrize("extra", [ABSENT, None, {}, {"coins": None}, {"coins": {}}, {"coins": ""}])
def test_a_run_with_no_coins_record_has_no_key(extra):
    rc = SimpleNamespace(run_root=_root("run 1"), **({} if extra is ABSENT else {"extra": extra}))
    for keywords in (CC.positions, CC.identities):
        with pytest.raises(ValueError, match=f"run root {_root('run 1').hex()[:16]}: no coins"):
            keywords(rc)


def test_a_second_session_for_the_commits_root_is_refused(tmp_path, monkeypatch):
    """The gate refuses a second open for a root, and so does the verifier, whichever challenge phase the Commit carries, when a
    ledger shows one."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0"])
    again = CC.of_options(_options(), 1, gate_run=auditor.run)
    with pytest.raises(CoinError, match="the challenger gate refused open .*has a session"):
        again.draw(roots[0])
    auditor.gate.open(again.reserved["session"], roots[0].hex())
    why = _reason(auditor, records, roots, sid)
    assert why.startswith("the Commit's challenger session is not trusted: the auditor's ledger is refused: ") and (
        "a second open for root" in why)


def test_a_refusal_quotes_no_secret_of_a_gate_answer_it_cant_read():
    """An open's answer holds its session's secret. `ChallengerGate.call` quotes an answer it can't read as JSON without
    its long hex runs, so neither the secret nor a part of it past the quote's cut is in the refusal; a failed exit
    whose answer is no refusal quotes nothing of it, and a refusal's own words are still quoted."""
    secret = "5e" * 32
    answer = json.dumps({"session": "s1", "port": 7811, "secret": secret, "root": "00" * 64, "commitment": None})
    noisy = "Warning: a line ssh wrote first\n" + answer
    shown = noisy.replace(secret, CC.HEX_WITHHELD).replace("00" * 64, CC.HEX_WITHHELD)
    for rc, text, why in ((0, noisy, shown), (0, "x" * 290 + secret, "x" * 290 + CC.HEX_WITHHELD[:10]), (255, answer, "None"),
                          (3, json.dumps({"refused": "root has a session"}), "root has a session")):
        with pytest.raises(CoinError) as e:
            CC.ChallengerGate("ssh gate", run=lambda argv, got=(rc, text): got).call("open", "--session", "s1")
        assert str(e.value) == f"the challenger gate refused open (exit {rc}): {why}" and secret[:16] not in str(e.value)


def test_coins_held_in_the_commits_process_credit_nothing(tmp_path, monkeypatch):
    """Without a gate the run's coins are this process's own bytes: the Commit runs, as a measurement, and the verifier
    refuses its coins by name; ``--replay-challenge`` then names the C2 replay's challenge."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0"])
    assert CC.of_options(_options(challenger_gate=None, challenger_peer=None), 1) is None
    rc = SimpleNamespace(run_root=roots[0], extra={})
    kw = CC.positions(rc, None)
    assert rc.extra["coins"]["source"] == CC.IN_PROCESS and kw["source"] == bytes.fromhex(rc.extra["coins"]["keys"][CC.POSITIONS])
    assert CC.replay_challenge(rc, "abcd") == ("abcd", {"source": "flag"})
    assert CC.replay_challenge(rc, None)[1] == {"source": CC.IN_PROCESS, "family": CC.REPLAY, "index": None}
    assert _reason(auditor, [rc.extra["coins"]], roots, sid) == (
        "the Commit's coins were flipped in its own process, not by the auditor device's challenger: a measurement, which "
        "credits nothing")
    assert _reason(auditor, [*records, rc.extra["coins"]], [*roots, roots[0]], sid).startswith(
        "the Commit's coins were flipped in its own process")


def test_a_ledger_cut_before_the_sessions_end_is_refused(tmp_path, monkeypatch):
    """The ledger as published before the challenge phase's end entry (or a cut head beside the full one that doesn't extend
    it) seals none of its files: refused."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0", "run 1"])
    cut = auditor.heads(auditor.gate.lines[:-1])
    why = _reason(auditor, records, roots, sid, heads=cut)
    assert why.startswith(f"the Commit's challenger session is not trusted: the auditor's ledger has no end for session {sid}")
    assert _reason(auditor, records, roots, sid, heads=[*cut, *auditor.heads()]) is None
    forked = [*auditor.gate.lines[:-1], auditor.gate.lines[-1].replace('"rc":0', '"rc":2')]
    assert "not trusted" in _reason(auditor, records, roots, sid, heads=[*auditor.heads(forked), *auditor.heads()])


def test_the_commits_options_and_draws_refuse_by_name(tmp_path, monkeypatch):
    """The gate and the peer go together, the gate is one source of the C2 replay's challenge, a Commit with no
    instrumented run reserves nothing, a vllm-v1 root flips no coins, the challenge phase flips one coin of each family a run
    and no more, a run's samples read only coins flipped after its own root, and a gate refusal names itself. The gate's
    ``ledger`` reads as its lines."""
    for kw, match in (({"challenger_peer": None}, "go together"), ({"challenger_gate": None}, "go together"),
                      ({"replay_challenge": "ab"}, "two sources")):
        with pytest.raises(SystemExit, match=match):
            CC.of_options(_options(**kw), 1)
    with pytest.raises(SystemExit, match="not without one"):
        CC.of_options(_options(), 0, gate_run=lambda argv: (0, "{}"))
    with pytest.raises(SystemExit, match="--challenger-gate: the challenger gate refused reserve \\(exit 3\\): busy"):
        CC.of_options(_options(), 1, gate_run=lambda argv: (3, json.dumps({"refused": "busy"})))
    with pytest.raises(CoinError, match="refused status \\(exit 255\\): ssh: connect"):
        CC.ChallengerGate(GATE, lambda argv: (255, "ssh: connect to host auditor")).call("status", "s")
    lines = ['{"kind":"period-open"}', '{"kind":"reserve"}']
    asked: list[list[str]] = []

    def gate(argv: list[str]) -> tuple[int, str]:
        asked.append(argv)
        return 0, "".join(f"{x}\n" for x in lines)

    assert CC.ChallengerGate(GATE, gate).ledger() == lines
    assert asked[0][-1] == "ledger"
    with pytest.raises(CoinError, match="refused ledger \\(exit 3\\)"):
        CC.ChallengerGate(GATE, lambda argv: (3, json.dumps({"refused": "no such verb"}))).ledger()
    auditor = _Auditor(tmp_path, monkeypatch)
    coins = CC.of_options(_options(), 1, gate_run=auditor.run)
    with pytest.raises(CoinError, match="not this run's 32-byte root \\(vllm-v1\\)"):
        coins.draw(hashlib.sha256(b"v1").digest())
    coins.draw(_root("run 0"))
    with pytest.raises(CoinError, match="holds coins for 1 runs, and each is flipped"):
        coins.draw(_root("run 1"))
    coins.close()
    rc = SimpleNamespace(run_root=_root("run 1"), extra={"coins": {"root": _root("run 0").hex(), "keys": {}}})
    with pytest.raises(ValueError, match="no coins flipped after it"):
        CC.positions(rc)


def test_a_tp_pair_takes_its_coins_after_the_root_over_its_ranks(tmp_path, monkeypatch):
    """A TP pair has one root, over its ranks' roots, and its coins follow that root: this process's own bytes without a
    gate, a key of each family, and the challenger's with one, which the verifier takes as it takes a run's. `tp_keys`
    reads the two sources of the pair's samples from either record."""
    root = _root("pair 0")
    own = CC.tp_draw(None, root)
    assert (own["source"], own["root"], sorted(own["keys"])) == (CC.IN_PROCESS, root.hex(), sorted(CC.FAMILIES))
    assert CC.tp_keys(own) == (bytes.fromhex(own["keys"][CC.POSITIONS]), bytes.fromhex(own["keys"][CC.IDENTITIES]))
    auditor = _Auditor(tmp_path, monkeypatch)
    coins = CC.of_options(_options(), 1, gate_run=auditor.run)
    theirs = CC.tp_draw(coins, root)
    assert (theirs["source"], theirs["index"], theirs["root"]) == (CC.CHALLENGER, 0, root.hex())
    assert CC.tp_keys(theirs) == (bytes.fromhex(theirs["keys"][CC.POSITIONS]), bytes.fromhex(theirs["keys"][CC.IDENTITIES]))
    assert coins.close() is None
    auditor.end(coins.reserved["session"])
    assert _reason(auditor, [theirs], [root], coins.reserved["session"]) is None


@pytest.mark.parametrize(("change", "theirs"), [
    ({"scheme": "another-scheme"}, "another-scheme "),
    ({"families": [["positions", 1]]}, f"{CC.SCHEME_TAG} \\[\\('positions', 1\\)\\]"),
])
def test_a_challenger_whose_coins_are_not_the_ones_reserved_is_refused_by_name(tmp_path, monkeypatch, change, theirs):
    """The Commit reads the challenger's commitment when it opens its challenge phase, before any coin: one of another
    scheme, or of other families than a coin of each a run, is refused with both sides named, and the phase is closed."""
    auditor = _Auditor(tmp_path, monkeypatch)
    coins = CC.of_options(_options(), 1, gate_run=auditor.run)
    session = auditor.sessions[coins.reserved["session"]]
    session.update(change)
    with pytest.raises(CoinError, match=f"the challenger's coins are {theirs}.*, not the Commit's {CC.SCHEME_TAG} "):
        CC.positions(SimpleNamespace(run_root=_root("run 0"), extra={}), coins)
    assert coins.client is None and coins.close() is None
    session["thread"].join()
    assert session["reason"] is None


NOT_ITS_COIN = "run {0}'s coins are not coin {0} of the commitment the auditor's challenger signed"


def test_coins_that_are_not_one_record_a_run_of_record_are_refused_before_a_ledger_is_read(tmp_path, monkeypatch):
    """The verifier takes a coins record for each run of record, at least one, and each root of record whole: a Commit with a record
    too few or too many, with none, or with a root of another length is refused by name, and no ledger is read for it."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0", "run 1"])
    no_ledger = [tmp_path / "no-such-windows.jsonl"]
    for runs, of_record in (([], []), (records[:1], roots), (records, roots[:1]), ([*records, records[1]], roots)):
        why = _reason(auditor, runs, of_record, sid, heads=no_ledger)
        assert why.startswith(f"the Commit's coins name {len(runs)} runs' "), why
        assert why.endswith(f", not one for each of its {len(of_record)} runs of record"), why
    for short in ([roots[0], roots[1][:32]], [roots[0][:-1], roots[1]], [roots[0] + b"\x00", roots[1]], [b"", roots[1]]):
        assert _reason(auditor, records, short, sid, heads=no_ledger) == (
            f"a run's root of record is not {CC.ROOT_BYTES} bytes (rows-sha512 or the TP run root v2)")
    assert _reason(auditor, records, roots, sid) is None


def test_a_run_whose_coins_are_not_its_own_coin_of_the_signed_commitment_is_refused_by_name(tmp_path, monkeypatch):
    """Run i's coins are coin i of the commitment the challenger signed for the Commit's challenge phase. A record that carries
    another run's index, or names another commitment or none, is refused at the first such run, before any opening is read."""
    auditor = _Auditor(tmp_path, monkeypatch)
    records, roots, sid = _commit(auditor, ["run 0", "run 1"])
    assert _reason(auditor, [records[0], records[1] | {"index": 0}], roots, sid) == NOT_ITS_COIN.format(1)
    assert _reason(auditor, [records[0], _with(records[1], "index", ABSENT)], roots, sid) == NOT_ITS_COIN.format(1)
    assert _reason(auditor, [records[1], records[0]], roots, sid) == NOT_ITS_COIN.format(0)
    for value in (ABSENT, None, "", "00" * 64, records[0]["session"]["commitment"][:-2]):
        named = [records[0], records[1] | {"session": _with(records[1]["session"], "commitment", value)}]
        assert _reason(auditor, named, roots, sid) == NOT_ITS_COIN.format(1), value
    assert _reason(auditor, records, roots, sid) is None


def test_a_challenge_phase_reserved_for_more_runs_than_the_commit_has_of_record_is_refused_with_both_named(tmp_path, monkeypatch):
    """The challenge phase holds a coin of each family for each run of record and no more: one reserved for three runs, two of
    which took their coins and are of record, is refused, with the challenger's families and the Commit's named."""
    auditor = _Auditor(tmp_path, monkeypatch)
    coins = CC.of_options(_options(), 3, gate_run=auditor.run)
    runs = [SimpleNamespace(run_root=_root(name), extra={}) for name in ("run 0", "run 1")]
    for rc in runs:
        CC.positions(rc, coins)
    assert coins.close() is None
    sid = coins.reserved["session"]
    auditor.end(sid)
    theirs = [(f, 3) for f in CC.FAMILIES]
    assert _reason(auditor, [rc.extra["coins"] for rc in runs], [rc.run_root for rc in runs], sid) == (
        f"the challenger's coins are {CC.SCHEME_TAG} {theirs}, not the Commit's {CC.families(2)}")


def test_the_gate_s_command_takes_each_request_as_one_shell_quoted_word_and_answers_by_its_exit_code_and_output():
    """Without a stand-in the gate is a process: its command's words, then the request as one word, quoted so that the gate's forced
    command splits it into the words it was; the answer is what the process writes, and a refusal is its exit code."""
    echo = "import json, sys; print(json.dumps({'argv': sys.argv[1:]}))"
    gate = CC.ChallengerGate(shlex.join([sys.executable, "-c", echo, "first"]))
    assert gate.call("open", "--session", "s 1", "--root", "ab") == {"argv": ["first", "open --session 's 1' --root ab"]}
    assert [json.loads(line) for line in gate.ledger()] == [{"argv": ["first", "ledger"]}]
    busy = "import json, sys; print(json.dumps({'refused': 'busy'})); sys.exit(3)"
    with pytest.raises(CoinError, match="the challenger gate refused status \\(exit 3\\): busy"):
        CC.ChallengerGate(shlex.join([sys.executable, "-c", busy])).call("status", "s1")


@pytest.mark.parametrize("change", [{"seq": None}, {"seq": -1}, {"root": "ab"}, {"commitment": "AB" * 64}, {"commitment": None},
                                    {"secret": "5e"}])
def test_an_open_answer_that_is_not_a_session_is_refused_as_the_gate_s_answer_without_its_secret(change):
    """The gate's answer to an open is the session the Commit carries, with the hello's secret. One that is not a session (no
    ledger `seq`, a root or a commitment that is not 128 lowercase hex, none from `status` either, a secret of another length)
    is refused as the gate's open answer before any connection, and what is quoted of it holds no secret."""
    secret = "5e" * 32
    answer = {"session": "s1", "seq": 1, "root": _root("run 0").hex(), "commitment": "ab" * 64, "port": 7811, "secret": secret} | change
    asked: list[str] = []

    def gate(argv: list[str]) -> tuple[int, str]:
        asked.append(shlex.split(argv[-1])[0])
        return 0, json.dumps({"reserve": {"session": "s1"}, "open": answer, "status": {"session": "s1", "commitment": None}}[asked[-1]])

    coins = CC.ChallengePhase.reserve(CC.ChallengerGate(GATE, gate), PEER, 1, address=lambda port: pytest.fail("no connection is made"))
    with pytest.raises(CoinError, match="^the challenger gate's open answer: pouw setting 'session' is the challenger gate's open answer") as e:
        CC.positions(SimpleNamespace(run_root=_root("run 0"), extra={}), coins)
    assert secret not in str(e.value) and str(e.value).endswith(" with a secret (not quoted)")
    assert asked == ["reserve", "open"] + ["status"] * (answer["commitment"] is None) and coins.client is None and coins.close() is None


def test_the_salt_pipes_carry_the_root_out_and_the_runs_two_messages_back(tmp_path):
    """`SaltPipes`: the weights' root goes out as one hex line, and the job's answer, the commitment and opening the
    prover received and the run's salt epoch, comes back; an answer that is not that line, and a directory without the
    two named pipes, are refused by name."""
    import os

    with pytest.raises(ValueError, match="is not a named pipe: the serving job makes both before the serve"):
        CC.SaltPipes(tmp_path)
    for name in (CC.ROOT_PIPE, CC.COINS_PIPE):
        os.mkfifo(tmp_path / name, 0o600)
    heard: list[str] = []

    def job(answer: str) -> None:
        with open(tmp_path / CC.ROOT_PIPE) as f:
            heard.append(f.readline())
        with open(tmp_path / CC.COINS_PIPE, "w") as f:
            f.write(answer)

    salt = CC.SaltPipes(tmp_path)
    for answer, want in ((json.dumps({"commitment": {"c": 1}, "opening": {"o": 2}, "pass_index": 3}) + "\n",
                          ({"c": 1}, {"o": 2}, 3)), ("refused\n", None)):
        t = threading.Thread(target=job, args=(answer,))
        t.start()
        if want is None:
            with pytest.raises(CoinError, match="the salt pipe answered 'refused', not one JSON line"):
                salt(bytes(64))
        else:
            assert salt(bytes([7]) * 64) == want
        t.join()
    assert heard == ["07" * 64 + "\n", "00" * 64 + "\n"]
