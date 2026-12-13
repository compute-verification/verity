"""PoUS's run as a spec on the runtime (`PousVerifier.RunSpec`, which `pous-run-protocol spec` hosts, here under the
test signers' schemes): the prover, the memory attester and the verifier each ask the Lean loop for their moves. The
prover's device holds the adapter's store that a run of the setup's spec left before it at the small point
(`loop_devices.set_up`), whose verifier's kept setup is the run's `setup` parameter, and
the attester's the signing key, and the prover says the statement first (`Core.Hosted.asAdaptive`) (`period_prover.programs`, `memory_attester.programs`); every other byte is Lean's. One
honest run at a small point, on what that setup published, is accepted by the run's check, on the statement that says
what the check publishes, and the record the attester signed has its own clock's readings: each block reached it one
link's latency each way after it sent the index. Where the limit is shorter than that, the first timed block is late
(a warm-up is not timed): the attester signs its record as ended late after it, and the verifier refuses it by name.
The session id is derived from the audit and the setup, and the attester signs once under an id, and only under the id
what it is handed beside it derives."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
import verity_difftest as D
from test_run import LEAN, M

from tests.verity.protocols.accounting.memory import loop_devices as L
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import period_prover
from verity.protocols.accounting.memory.pous.verifier import period
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

TEST_ID = mc.TEST_PREFIX + period.PROTOCOL
ADAPTIVE = f"adaptive({TEST_ID})"
STORE = bytes(range(48))
K, WARMUPS = 3, 1
#: ns: each link takes 1 ms in a simulated run, so a block reaches the attester 2 ms after it sent the index
ROUND_TRIP_NS = 2_000_000
ATTESTER = "memory"
LATE_REFUSED = "the memory attester signed its record of a late answer"
AUDIT = bytes(range(64))


def session_log(tmp: Path) -> mc.SessionLog:
    """A memory attester's session log of its own under `tmp`, with no id used."""
    path = tmp / "sessions"
    mc.SessionLog.create(path)
    return mc.SessionLog(path)


def one_run(tmp_path: Path, limit_ns: int):
    """One run at the small point with `K` timed rounds within `limit_ns`, on the store's setup: the run, the spec, and
    the evidence the prover's device gave."""
    spec = loop.Hosted.of((str(D.build(LEAN, "pous-run-protocol")), "--test", "spec"), ADAPTIVE)
    point = period.point_for(len(STORE), period.W, period.C0, k=K, limit_ns=limit_ns)
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    store = L.set_up(L.tensor(STORE), point.params.blocks_per_segment, width=L.SMALL)
    assert store.params == point.params
    held = store.held()
    params = {"audit": AUDIT.hex(), "point": period.point_json(point), "setup": store.published().to_json(),
              "trusted": [signer.public_key.hex()], "warmups": WARMUPS}
    statement = {"profile": period.profile(point), "public": period.certify(point)}
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    programs, evidence = period_prover.programs(held), []
    prover = {**programs, "evidence": lambda session: evidence.append(programs["evidence"](session)) or evidence[-1]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"pous run spec",
            authenticate=False, capabilities={"prover": {"programs": {TEST_ID: prover}, "given": loop.adaptive(statement, b"")},
                                              ATTESTER: {"programs": {TEST_ID: mc.programs(signer, session_log(tmp_path))}}})
    return r, spec, evidence


def test_one_honest_run_is_accepted_and_its_record_has_the_attester_s_timestamps(tmp_path) -> None:
    r, spec, evidence = one_run(tmp_path, ROUND_TRIP_NS + 1_000_000)
    assert spec.parties == ("prover", ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("prover", "verifier"): 1 + 1, ("verifier", "prover"): 1 + 1, ("verifier", ATTESTER): 1 + 1,
                    (ATTESTER, "prover"): 1 + WARMUPS + K + 2, ("prover", ATTESTER): WARMUPS + K}
    rounds = json.loads(evidence[0])["session"]["signed"]["rounds"]
    assert [each["receipt_ns"] - each["send_ns"] for each in rounds] == [ROUND_TRIP_NS] * K


def verdicts(r) -> list[dict]:
    """The verdicts the verifier gives in its record: each run's, the outermost last."""
    said = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record" and e.kind == "output"]
    return [s for s in said if "run" in s]


def test_a_block_past_the_limit_is_signed_late_and_refused_by_name_and_a_warm_up_is_not_timed(tmp_path) -> None:
    r, _, evidence = one_run(tmp_path, ROUND_TRIP_NS - 1_000_000)
    assert r.status == "refused" and r.outcomes["verifier"]["refused"] == "rejected", r.outcomes
    assert r.outcomes[ATTESTER]["refused"] is None, r.outcomes
    signed = json.loads(evidence[0])["session"]["signed"]
    late, = signed["rounds"]
    assert signed["ended"] == "late" and late["j"] == 0
    assert verdicts(r)[-2]["reason"] == (f"{LATE_REFUSED}: round 0, sent at {late['send_ns']} ns and answered at "
                                         f"{late['receipt_ns']} ns")
    assert r.outcomes["verifier"]["outcome"]["bit"] is False


def test_the_attester_signs_once_under_an_id_and_only_under_the_id_its_audit_derives(tmp_path) -> None:
    sign = mc.programs(M.test_signer(M.SECRETS[0], 2, 1), session_log(tmp_path))["sign"]
    commitment, salt = bytes(range(64, 128)), bytes(mc.SALT_BYTES)
    named = mc.session_id(AUDIT, commitment, salt) + AUDIT + commitment + salt
    assert json.loads(sign(named + bytes(64)))["signature"]
    with pytest.raises(mc.SessionLogError, match=mc.SESSION_CLAIMED):
        sign(named + bytes(range(64)))
    with pytest.raises(ValueError, match=mc.UNDERIVED):
        sign(bytes(32) + AUDIT + commitment + salt + bytes(64))
