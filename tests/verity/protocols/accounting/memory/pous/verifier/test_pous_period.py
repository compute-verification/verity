"""`pous.period`, the period hook, in Python: which points it certifies at (`certificate`, `point_for`), a node's store
kept and reloaded, and what an audit at the certified point publishes. Its answers against the Lean's are
`verifier/check/tests/test_run_protocol.py`'s."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from fractions import Fraction

import pytest
from pous_fakes import Clock
from pous_test_signer import SCHEMES, TestSigner, session_log

from tests.verity.protocols.accounting.memory import loop_devices as L
from verity.protocols.accounting.memory.pous.attester import memory_attester as mc
from verity.protocols.accounting.memory.pous.prover import period_prover
from verity.protocols.accounting.memory.pous.verifier import period
from verity.protocols.accounting.memory.pous.verifier import run as R
from verity.protocols.accounting.memory.pous.verifier.schemes import p2 as P2
from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import P2Params
from verity.protocols.accounting.memory.pous.verifier.verifier import VerifierKey

TEST_ID = mc.TEST_PREFIX + period.PROTOCOL
SALT = hashlib.sha512(b"the setup's salt").digest()[:R.SALT_BYTES]
EPS = Fraction(1, 100) + Fraction(1, 2 ** 128)


def test_the_default_point_is_the_smallest_the_family_certifies():
    """`point_for`'s default holds the store at P2's registered width and prime, at least `2^8` blocks, the deployed `k`
    and `Δ + RTT`: `P2SlackFamilyUncond`'s range, where the run certifies `⌊ρ·blocks·w⌋` at `1% + 2^-128`. The toy's
    6,240,150-byte store is 3,039 blocks there. The registered point keeps its own certificate (8 segments), and the
    small point (`point_for(size, W, C0)`) certifies nothing."""
    pb = 2054
    for size, blocks, segments in ((0, 256, 1), (256 * pb, 256, 1), (256 * pb + 1, 257, 1), (6_240_150, 3_039, 1),
                                   (3 * 65_536 * pb, 196_608, 3)):
        pt = period.point_for(size)
        q = pt.params
        assert (q.w, q.c0, q.blocks, q.segments, pt.k, pt.limit_ns) == (16448, 21065, blocks, segments, 105, 854_000)
        assert period.gaps(pt)[1] == [] and period.certificate(q).segments is None
        assert period.certify(pt) == {"certified": True, "eps": str(EPS), "s_bits": blocks * 16448 * 18 // 19}
    assert period.certify(period.point_for(0))["s_bits"] == 3_989_072
    assert period.certificate(R.DEPLOYED.params) == P2.P2(R.DEPLOYED.params).certificate
    assert period.certificate(R.DEPLOYED.params).segments == 8
    small = period.point_for(2000, period.W, period.C0)
    assert (small.params.w, small.params.c0, small.params.blocks) == (1024, 105, 16)
    assert period.certify(small) == {"certified": False, "eps": "0", "s_bits": 0}
    assert period.gaps(small)[1] == [f"P2 has no certificate at (w, c0, blocks) = (1024, 105, {small.params.blocks})"]
    assert period.gaps(R.Point(R.DEPLOYED.params, 104, R.DEPLOYED.limit_ns))[1] == ["k = 104 is below the certificate's 105"]


def test_demo_bs_store_is_certified_by_period_held_at():
    """Above the family's `2^23` blocks the run takes `periodHeldAt` (`p2.wide_certificate`) to `2^27`, in any number of
    segments: at Demo B's store, 1038 segments of `2^16` blocks, it certifies `PeriodHeldDemo`'s 1,060,008,348,186 bits
    at `1% + 2^-128` under `WIDE_CLAIMS`, refuses a `k` below 105 as the family does, and past `2^27` names the gap."""
    def at(bps: int, segments: int, k: int = 105) -> R.Point:
        return R.Point(P2Params(16448, 21065, bps, segments), k, R.DEPLOYED.limit_ns)

    demo = at(1 << 16, 1038)
    assert demo.params.blocks == 68_026_368
    assert period.certify(demo) == {"certified": True, "eps": str(EPS), "s_bits": 1_060_008_348_186}
    prof = period.profile(demo)
    assert prof["gaps"] == [] and prof["certificate"]["theorem"] == "Pous.Period.SecurityProofs.periodHeldAt"
    assert prof["certificate"]["claims"] == list(P2.WIDE_CLAIMS) and prof["certificate"]["segments"] is None
    assert period.point_for(1038 * 65_536 * 2054).params == demo.params
    assert period.gaps(at(1 << 16, 1038, 104))[1] == ["k = 104 is below the certificate's 105"]
    assert period.certificate(at(1 << 16, 128).params).theorem == "Pous.SecurityProofs.P2SlackFamilyUncond"
    for bps, segments in ((1 << 16, 129), ((1 << 16) - 1, 129), (1 << 16, 1 << 11)):
        assert period.certificate(at(bps, segments).params).theorem == "Pous.Period.SecurityProofs.periodHeldAt"
        assert period.certify(at(bps, segments))["s_bits"] == bps * segments * 16448 * 18 // 19
    past = at(1 << 16, (1 << 11) + 1)
    assert period.certify(past) == {"certified": False, "eps": "0", "s_bits": 0}
    assert period.gaps(past)[1] == [f"P2 has no certificate at (w, c0, blocks) = (16448, 21065, {(1 << 27) + (1 << 16)})"]


def test_320_reads_keep_the_105_read_certificates():
    """At `k ≥ 320` challenges the run keeps the 105-read certificates and their `1% + 2^-128`: the registered point
    under `P2SlackFamilyUncond`, Demo B's store and `2^27` blocks under `periodHeldAt`. `ObligationWide320`'s `2^-20`
    (`p2.wide320_certificate`, from the open conjecture `P2RingRoundSecureWide`) is no run's certificate."""
    def at(bps: int, segments: int, k: int) -> R.Point:
        return R.Point(P2Params(16448, 21065, bps, segments), k, R.DEPLOYED.limit_ns)

    for bps, segments, theorem in ((1 << 16, 8, "Pous.SecurityProofs.P2SlackFamilyUncond"),
                                   (1 << 16, 1038, "Pous.Period.SecurityProofs.periodHeldAt"),
                                   (1 << 16, 1 << 11, "Pous.Period.SecurityProofs.periodHeldAt")):
        for k in (319, 320, 321):
            pt, s_bits = at(bps, segments, k), bps * segments * 16448 * 18 // 19
            assert period.certify(pt) == {"certified": True, "eps": str(EPS), "s_bits": s_bits}
            prof = period.profile(pt)
            assert prof["gaps"] == [] and prof["certificate"]["theorem"] == theorem and prof["certificate"]["k"] == 105
    assert period.certify(at(1 << 16, 8, 320))["s_bits"] == 8_169_621_180
    assert period.certify(at(256, 1, 320)) == {"certified": True, "eps": str(EPS), "s_bits": 256 * 16448 * 18 // 19}
    assert period.certify(at(1 << 16, (1 << 11) + 1, 320))["certified"] is False


def test_a_kept_store_is_audited_again(tmp_path):
    """The adapter's store, set up once and saved as an audit holds it (`EncodedStore.save`), loads as it was, and each
    audit of it is a fresh session: two periods, each accepted, under session ids of their own."""
    held = L.held(b"a period's records", hashlib.sha512(b"setup coins").digest(), period.point_for(18, period.W, period.C0))
    held.save(tmp_path / "pous-store")
    again = period_prover.EncodedStore.load(tmp_path / "pous-store")
    assert again == dataclasses.replace(held, blocks=tuple(held.blocks)) and len(again.blocks) == held.point.params.blocks
    signer, log = TestSigner(b"period", 3), session_log()
    got = [period_prover.audit("n0", again, hashlib.sha512(b"coins %d" % i).digest(), signer=signer, log=log, schemes=SCHEMES,
                        protocol=TEST_ID, clock=Clock(10 ** 9)) for i in range(2)]
    assert [p.verdict for p in got] == ["accept", "accept"] and got[0].case["params"] != got[1].case["params"]
    assert {p.public("s_bits") for p in got} == {0}


def _certified_store() -> period_prover.EncodedStore:
    """A `C*` of uniformly random canonical blocks at the certified point, with a setup case of its own: what the run
    checks of it (the table, its root and the session) doesn't read how it was encoded, and a 256-block encode is 16
    core-minutes. No setup accepts it (a random block is no codeword), so the tie refuses its audits."""
    pt = period.point_for(0)
    q = pt.params
    blocks = tuple(b"\x00" + os.urandom(q.block_bytes - 1) for _ in range(q.blocks))
    digests = b"".join(mc.block_digest(b) for b in blocks)
    rows = [digests[64 * i:64 * (i + 1)] for i in range(q.blocks)]
    root, commitment = VerifierKey.from_row_digests(q, SALT, rows).root, hashlib.sha512(b"W").digest()
    return period_prover.EncodedStore(pt, R.Setup(q.blocks, commitment, root, SALT), blocks, digests,
                               period.setup_case(q, commitment, SALT, [list(blocks)]))


def _run_of(case: dict) -> tuple:
    """`run.check_at`'s inputs from the run protocol's case, under the test signers' schemes."""
    ev, p = json.loads(bytes.fromhex(case["evidence"])), case["params"]
    return (period.point_of(p["point"]), SCHEMES, [bytes.fromhex(t) for t in p["trusted"]],
            R.Setup.from_json(json.loads(bytes.fromhex(case["commitment"]))), bytes.fromhex(ev["digests"]),
            R.ChallengePhaseRecord.from_json(ev["session"]), bytes.fromhex(p["session_id"]))


def test_an_audit_at_the_certified_point_checks_its_run():
    """At the certified point the run's check accepts an honest session and refuses a prover that answers every other
    block with zeros, and what an accepted run there publishes is `s_bits = ⌊ρ·256·16448⌋` = 3,989,072 at
    `1% + 2^-128`, with no gap, under `P2SlackFamilyUncond`. This `C*` is no setup's, so the answer is the tie's refusal;
    an accepted, certified audit through the tie is `verifier/check/tests/test_run_protocol.py`'s (slow: a 256-block encode)."""
    held, signer = _certified_store(), TestSigner(b"certified", 3)
    kw = dict(signer=signer, log=session_log(), schemes=SCHEMES, protocol=TEST_ID, clock=Clock(10 ** 9))
    honest = period_prover.audit("n0", held, hashlib.sha512(b"coins").digest(), **kw)
    assert honest.verdict == "reject" and honest.answer["reason"].startswith("setup: "), honest.answer
    R.check_at(*_run_of(honest.case))
    assert period.certify(held.point) == {"certified": True, "eps": str(EPS), "s_bits": 3_989_072}
    prof = period.profile(held.point)
    assert prof["gaps"] == [] and prof["certificate"]["theorem"] == "Pous.SecurityProofs.P2SlackFamilyUncond"
    zeros = period_prover.audit("n0", held, hashlib.sha512(b"coins 2").digest(),
                         prover=lambda blocks: lambda i: bytes(len(blocks[i])) if i % 2 else blocks[i], **kw)
    assert zeros.verdict == "reject" and (zeros.public("s_bits"), zeros.eps) == (0, 0)
    with pytest.raises(R.Refused):
        R.check_at(*_run_of(zeros.case))
