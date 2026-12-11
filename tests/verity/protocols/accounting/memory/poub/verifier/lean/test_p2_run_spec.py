"""PoUB-P2's run as a spec on the runtime (`Poub.P2RunSpec`, which `poub-p2-protocol spec` hosts): the prover, the
memory attester and the verifier each ask the Lean loop for their moves. The prover's device holds the 9-unit store of
`test_p2_party.py` (`p2_party_prover.programs`) and the attester's the signing key (`memory_attester.programs`), and the
prover says the statement first (`Core.Hosted.asAdaptive`); every other byte is Lean's, the registration derived from
PoUS's setup and point in the auditor's parameters, the attester's coins derived from its one secret, which it commits
to before the first challenge and opens to the verifier after its signature. One honest run at the auditor's `SESSION`,
in simulated time, is accepted by the session's check on the statement of what it publishes: its span bounds the
windows' lengths, each boundary a tick past its window, and the last window's allowance, with `SPAN_ALLOWANCE`. A store whose receipts skip a unit's
reads is rejected by the attester's session: it samples nothing more, signs its log through the rejection, and the check
refuses the run naming the window's failure."""

from __future__ import annotations

import fcntl
import json
import shutil
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest
from test_p2_party import Clock, Prover, signer, store  # noqa: F401

from verity.protocols.accounting.memory.poub.prover import p2_party_prover
from verity.protocols.accounting.memory.poub.verifier import p2, p2_case, p2_lean, p2_parties, pooled
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.runtime import loop
from verity.runtime.runner import run

pytestmark = pytest.mark.skipif(shutil.which("lake") is None, reason="no Lean toolchain")

PACKAGE = Path(__file__).resolve().parents[8] / "verity/protocols/accounting/memory/poub/verifier/lean"
ATTESTER = "memory"
AUDIT = bytes(range(64))
DELTA = Fraction(1, 2**40)


def session_log(tmp: Path) -> mc.SessionLog:
    """A memory attester's session log of its own under `tmp`, with no id used."""
    path = tmp / "sessions"
    mc.SessionLog.create(path)
    return mc.SessionLog(path)


@pytest.fixture(scope="module")
def spec() -> loop.Hosted:
    """`poub-p2-protocol spec`, built in the package under the difftest's build lock (`p2_lean.BUILD_LOCK`)."""
    p2_lean.BUILD_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(p2_lean.BUILD_LOCK, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = subprocess.run(["lake", "build", p2_case.EXE], cwd=PACKAGE, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return loop.Hosted.of((str(PACKAGE / ".lake" / "build" / "bin" / p2_case.EXE), "spec"), f"adaptive({p2_parties.ID})")


#: what the statement's span adds to the windows' lengths, each boundary a tick past its window, and the last window's
#: allowance, as a divisor of them: on a real clock each boundary leaves, and the next window's first challenge after
#: it, as late as the attester's wake and its steps take
SPAN_ALLOWANCE = 10


def statement(reg: p2.Registration, auditor: dict) -> dict:
    """What the check publishes of an honest run held to `auditor` over every unit of `reg`, its span a bound that a
    run on simulated or real clocks meets."""
    windows, per = auditor["windows"], auditor["passes"] * reg.blocks
    sampled = min(auditor["samples"], per)
    b = pooled.bound([(per, sampled)] * windows, DELTA)
    wrong = -(-b.wrong.numerator // b.wrong.denominator)
    receipts = windows * per
    profile = {"bound": b.to_json(), "delta": str(DELTA), "draws": [sampled] * windows, "plan_units": reg.blocks,
               "receipts": receipts, "registration": reg.digest.hex(), "unit_bytes": p2.UNIT_BYTES,
               "units": reg.blocks, "windows": windows, "wrong": wrong}
    span = windows * (auditor["window_ns"] + 1) + auditor["deadline_ns"]
    span += span // SPAN_ALLOWANCE
    public = {"eps": str(Fraction(2**24 + windows * sampled, 2**64)), "q_bytes": (receipts - wrong) * p2.UNIT_BYTES,
              "span_ns": span}
    return {"profile": profile, "public": public}


def setup_params(reg: p2.Registration) -> dict:
    """The auditor's parameters `reg` is derived from (`P2RunSpec.registrationOf`): its node, and PoUS's point and
    setup at its store."""
    q = reg.params
    point = {"blocks_per_segment": q.blocks_per_segment, "c0": q.c0, "segments": q.segments, "w": q.w}
    return {"node": reg.node.hex(), "point": {"params": point},
            "setup": {"blocks": q.blocks, "commitment": reg.commitment.hex(), "root": reg.root.hex(),
                      "salt": reg.salt.hex()}}


def one_run(tmp_path: Path, spec: loop.Hosted, store, auditor: dict, **kw):
    reg = store.registration
    params = {"audit": AUDIT.hex(), "auditor": auditor, "not_before_ns": 0, **setup_params(reg),
              "trusted": [signer().public_key.hex()]}
    config = {"protocol": spec.id, "params": {"params": params},
              "party": [{"name": p, "machine": "local"} for p in spec.parties]}
    device = p2_party_prover.programs(Prover(store, Clock(), **kw))
    return run(config, spec.parties, "simulated", None, protocols={spec.id: loop.protocol(spec)}, seed=b"p2 run spec",
               authenticate=False, capabilities={"prover": {"programs": {p2_parties.ID: device},
                                                             "given": loop.adaptive(statement(reg, auditor), b"")},
                                                 ATTESTER: {"programs": {p2_parties.ID: mc.programs(signer(), session_log(tmp_path))}}})


def test_one_honest_run_at_the_auditors_session_is_accepted(tmp_path, spec, store) -> None:
    r = one_run(tmp_path, spec, store, p2_parties.SESSION)
    assert spec.parties == ("prover", ATTESTER, "verifier")
    assert r.status == "completed", r.outcomes
    assert r.outcomes["verifier"] == {"outcome": {"bit": True, "reason": None}, "refused": None}
    windows, passes = p2_parties.SESSION["windows"], p2_parties.SESSION["passes"]
    sent = Counter((p, e.channel) for p in spec.parties for e in r.transcripts[p]
                   if e.dir == "out" and e.channel in spec.parties)
    assert sent == {("verifier", ATTESTER): 1 + 1, ("verifier", "prover"): 1 + 1, ("prover", "verifier"): 1 + 1,
                    (ATTESTER, "prover"): 1 + windows * passes + windows + 2, ("prover", ATTESTER): windows * passes + windows,
                    (ATTESTER, "verifier"): 2}


def test_a_store_that_skips_a_units_reads_is_signed_and_refused_naming_its_failure(tmp_path, spec, store) -> None:
    r = one_run(tmp_path, spec, store, p2_parties.SESSION, skip=1)
    assert r.status == "refused" and r.outcomes["verifier"]["refused"] == "rejected", r.outcomes
    assert r.outcomes[ATTESTER]["refused"] is None, r.outcomes
    said = [json.loads(e.data) for e in r.transcripts["verifier"] if e.dir == "record" and e.kind == "output"]
    reason = [s for s in said if "run" in s][-2]["reason"]
    assert "the session was rejected: receipt at window 0" in reason, reason
    assert r.outcomes["verifier"]["outcome"]["bit"] is False
