"""Onsite's memory accounting as a list on the runtime (`Core.Onsite.memory`, which `onsite spec` hosts): one run each
of PoUS, PoUB-P2 and the wipe, by their own rounds, among the prover, the memory attester and the verifier. The store is
the committed 9-block `C*` of PoUB's fixture, set up for PoUS (`periods`), and PoUB-P2's registration is derived from
the same setup and point in its parameters, so the root PoUS's parameters name is the root PoUB's registration names,
and the list's statement, which the prover says as the run's first message, states it once. The prover's device gives
the store's functions and the wipe's fill, and the attester's one signing key at S1's deployed parameters; every other
byte is Lean's. One honest run in simulated time is accepted: each subprotocol's own check accepts its run on the
statement of what it publishes, and PoUS's and PoUB's last rounds hold their cases to the statement's store."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
from pathlib import Path

import periods
import pytest
import reference as R
import verity_difftest as D

from verity.protocols.accounting.memory.poub.prover import p2_party_prover
from verity.protocols.accounting.memory.poub.verifier import p2_parties
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import period_prover, wipe_prover
from verity.protocols.accounting.memory.pous.verifier import period as pous
from verity.protocols.accounting.memory.pous.verifier import streamed_wipe as sw
from verity.protocols.accounting.memory.pous.verifier import wipe_period as WP
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

ROOT = Path(__file__).resolve().parents[6]
ID = "verity/onsite/memory/v1"
ATTESTER = "memory"
POUB_TESTS = ROOT / "tests/verity/protocols/accounting/memory/poub/verifier/lean"
#: the wipe's labels, in fill messages of `CHUNK` labels, and its reads
LABELS, CHUNK, READS = 4, 3, 3
#: ns: each link takes 1 ms in a simulated run, so an answer reaches the attester 2 ms after it asked
LIMIT_NS = 3_000_000
#: the audit's binding each entry's session id is derived from
AUDIT = bytes(range(64))


def entries() -> tuple[list[dict], dict[str, dict], str, dict, dict[str, dict], dict[str, dict]]:
    """PoUS's, PoUB-P2's and the wipe's entries on the committed store -> each one's parameters, in that order; what
    each one's check publishes, by id; the store's root, hex; what serving made, by its name in the statement; and the
    prover's and the memory attester's programs, by id."""
    T = R.module("p2_party_sessions", POUB_TESTS / "test_p2_party.py")
    bandwidth = R.module("p2_run_spec", POUB_TESTS / "test_p2_run_spec.py")
    store = periods._committed(T)
    held, reg, signer = periods._held(store), store.registration, T.signer()
    held = dataclasses.replace(held, point=dataclasses.replace(held.point, limit_ns=LIMIT_NS))
    trusted = [signer.public_key.hex()]
    wipe = sw.WipeParams(LABELS, READS, 1, LIMIT_NS, (("gpu", LABELS * sw.LABEL_BYTES),))
    params = [
        {"audit": AUDIT.hex(), "point": pous.point_json(held.point), "setup": held.published.to_json(),
         "trusted": trusted, "warmups": 1},
        {"audit": AUDIT.hex(), "auditor": p2_parties.SESSION, "node": reg.node.hex(), "not_before_ns": 0,
         "point": pous.point_json(held.point), "setup": held.published.to_json(), "trusted": trusted},
        {"audit": AUDIT.hex(), "chunk": CHUNK, "fill": LABELS * sw.LABEL_BYTES, "k": READS, "labels": LABELS,
         "limit_ns": LIMIT_NS, "server": T.NODE.hex(), "tiers": [[t, b] for t, b in wipe.tiers], "trusted": trusted}]
    outputs = {pous.PROTOCOL: {"profile": pous.profile(held.point), "public": pous.certify(held.point)},
               p2_parties.ID: bandwidth.statement(reg, p2_parties.SESSION),
               WP.PROTOCOL: {"profile": WP.profile(wipe, sw.EGRESS_MAX_UNITS), "public": WP.uncounted(wipe)}}
    prover = {pous.PROTOCOL: period_prover.programs(held), WP.PROTOCOL: wipe_prover.programs(wipe),
              p2_parties.ID: p2_party_prover.programs(T.Prover(store, T.Clock()))}
    path = Path(tempfile.mkdtemp()) / "sessions"
    mc.SessionLog.create(path)
    log = mc.SessionLog(path)
    return params, outputs, reg.root.hex(), {}, prover, dict.fromkeys(outputs, mc.programs(signer, log))


def test_one_honest_run_of_the_three_on_one_store_is_accepted() -> None:
    spec = loop.Hosted.of((str(D.build(ROOT / "verity/protocols/onsite/verifier/lean", "onsite")), "spec"), ID)
    params, outputs, store, served, prover, attester = entries()
    said = loop.adaptive({"outputs": outputs, "values": {"store": store}, "served": served},
                       loop.frame([b""] * len(params)))
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    r = run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)},
            seed=b"onsite's memory list", authenticate=False,
            capabilities={"prover": {"programs": prover, "given": said},
                          ATTESTER: {"programs": attester}})
    assert spec.parties == ("verifier", "prover", ATTESTER)
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    bits = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record"]
    # the three runs are inside the run on the statement, which is after the statement and the verifier's copy of it
    assert sorted((b["run"], b["bit"]) for b in bits) == \
        [([], True), ([2], True), ([2, 0], True), ([2, 1], True), ([2, 2], True)]
