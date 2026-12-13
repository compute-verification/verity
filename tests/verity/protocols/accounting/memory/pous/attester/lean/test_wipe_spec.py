"""The streamed wipe's run as a spec on the runtime (`MemoryAttester.WipeSpec`, which `wipe-protocol-test spec` hosts
under the test signers' schemes): the prover, the memory attester and the verifier each ask the Lean loop for their
moves, the prover saying the statement first (`Core.Hosted.asAdaptive`). The attester sends the fill in two chunks, and
the prover's device keeps it and acks after the last; the attester's device holds the signing key
(`wipe_prover.programs`, `memory_attester.programs`); every other byte is Lean's, the attester's commitment to its coins
before its first read and its openings of them after the evidence among them. One honest run at a small fill is accepted
by the wipe's check, on the statement that says what the check publishes, with the limit one link's latency each way
after the attester sent each index, and a millisecond to spare. Where the limit is shorter than that round trip, the
first read is late: the attester challenges nothing after it, signs its record as ended late, and the verifier refuses
it by name."""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from pathlib import Path

import mc_cases as M
import pytest
import verity_difftest as D

from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import wipe_prover
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

TEST_ID = mc.TEST_PREFIX + WP.PROTOCOL
ADAPTIVE = f"adaptive({TEST_ID})"
#: the fill's labels, in messages of `CHUNK` labels: two, the last shorter
LABELS, CHUNK, K = 4, 3, 3
#: ns: each link takes 1 ms in a simulated run, so a label reaches the attester 2 ms after it sent the index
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
    """One run of `K` reads of a fill of `LABELS` labels within `limit_ns`: the run and the spec."""
    spec = loop.Hosted.of((str(D.build(M.PACKAGE, "wipe-protocol-test")), "spec"), ADAPTIVE)
    p = sw.WipeParams(LABELS, K, 1, limit_ns, (("gpu", LABELS * sw.LABEL_BYTES),))
    signer = M.test_signer(M.SECRETS[0], 2, 1)
    params = {"audit": AUDIT.hex(), "chunk": CHUNK, "fill": LABELS * sw.LABEL_BYTES, "k": K, "labels": LABELS,
              "limit_ns": limit_ns, "server": b"n0".hex(),
              "tiers": [[t, b] for t, b in p.tiers], "trusted": [signer.public_key.hex()]}
    statement = {"profile": WP.profile(p, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(p)}
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": party, "machine": "local"} for party in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"wipe spec",
            authenticate=False, capabilities={"prover": {"programs": {TEST_ID: wipe_prover.programs(p)},
                                                         "given": loop.adaptive(statement, b"")},
                                              ATTESTER: {"programs": {TEST_ID: mc.programs(signer, session_log(tmp_path))}}})
    return r, spec


def test_one_honest_run_is_accepted(tmp_path) -> None:
    r, spec = one_run(tmp_path, ROUND_TRIP_NS + 1_000_000)
    assert spec.parties == ("prover", ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("verifier", "prover"): 1 + 1, ("verifier", ATTESTER): 1 + 1, (ATTESTER, "prover"): -(-LABELS // CHUNK) + K + 2,
                    ("prover", ATTESTER): 1 + K, ("prover", "verifier"): 1 + 1, (ATTESTER, "verifier"): 2}


def test_a_label_past_the_limit_is_signed_late_and_refused_by_name(tmp_path) -> None:
    r, _ = one_run(tmp_path, ROUND_TRIP_NS - 1_000_000)
    assert r.status == "refused" and r.outcomes["verifier"]["refused"] == "rejected", r.outcomes
    assert r.outcomes[ATTESTER]["refused"] is None, r.outcomes
    said = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record" and e.kind == "output"]
    reason = [s for s in said if "run" in s][-2]["reason"]
    late = re.fullmatch(rf"{LATE_REFUSED}: round 0, sent at (\d+) ns and answered at (\d+) ns", reason)
    assert late is not None, reason
    assert int(late[2]) - int(late[1]) == ROUND_TRIP_NS
    assert r.outcomes["verifier"]["outcome"]["bit"] is False
