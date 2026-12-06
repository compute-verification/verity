"""PoUS's two sub-protocols whose parties run on the runtime, the memory attester's rounds (`challenger_party`,
`challenger_prover`) and the streamed wipe (`wipe_challenger`, `wipe_prover`), as one protocol of two sessions in one
process: the memory attester and the prover each have a sub-party in each session, on its own channel, and each
session's check accepts its honest prover."""

from __future__ import annotations

import pous_test_signer as ts
import test_pous_challenger_party as R
import test_pous_wipe_parties as W

from verity.protocol import composed
from verity.protocols.accounting.memory.pous.attester import challenger_party as CP
from verity.protocols.accounting.memory.pous.attester import challenger_session as CS
from verity.protocols.accounting.memory.pous.attester import wipe_challenger as WC
from verity.protocols.accounting.memory.pous.prover import challenger_prover as CR
from verity.protocols.accounting.memory.pous.prover import wipe_prover as WR
from verity.protocols.accounting.memory.pous.prover import wipe_store as WS
from verity.protocols.accounting.memory.pous.verifier import period, run
from verity.protocols.accounting.memory.pous.verifier import wipe_party as WP
from verity.runtime import sources as S
from verity.runtime.runner import run as deploy_run

ID = "verity/pous/tests/rounds-and-wipe"
PROTOCOL = composed(ID, {"rounds": CP.PROTOCOL | CR.PROTOCOL, "wipe": WC.PROTOCOL | WR.PROTOCOL})
ROUNDS_CHALLENGER, ROUNDS_PROVER = f"rounds.{CS.CHALLENGER}", f"rounds.{CS.PROVER}"
WIPE_CHALLENGER, WIPE_PROVER = f"wipe.{W.C}", f"wipe.{W.P}"


def test_one_process_runs_the_rounds_and_the_wipe_and_each_session_is_accepted() -> None:
    p, point, published, blocks, digests = R._in_process()
    every = list(PROTOCOL.subparties())
    assert every == [ROUNDS_CHALLENGER, ROUNDS_PROVER, WIPE_CHALLENGER, WIPE_PROVER]
    signer = ts.TestSigner(b"rounds key", 2)
    r = deploy_run(
        {"protocol": ID, "params": {"rounds": CS.request_of("n0", point, published.root),
                                    "wipe": WP.request_of("n0", W.PARAMS)}},
        every, "live", None, protocols={ID: PROTOCOL}, keys={s: W.PartyKey(s) for s in every}, verify=W.verify,
        capabilities={ROUNDS_CHALLENGER: {"signer": signer, "log": ts.session_log()},
                      ROUNDS_PROVER: {"store": lambda i: blocks[i]},
                      WIPE_CHALLENGER: W.challenger_capabilities(b"wipe key", W.PARAMS),
                      WIPE_PROVER: {"store": WS.Prover}},
        sources={ROUNDS_CHALLENGER: {"clock": S.VirtualClock(S.VirtualTime(R.Clock()()), 1_000),
                                     "coins": R.GivenCoins(S.SeededCoins(b"hiding").draw)},
                 WIPE_CHALLENGER: {"clock": S.VirtualClock(S.VirtualTime(W.T0), W.STEP), "coins": S.SeededCoins(W.SEED)}})
    assert r.status == "completed", r.outcomes
    rounds = r.outcomes[ROUNDS_CHALLENGER]["outcome"]
    answer = period.answer(point, ts.SCHEMES, (signer.public_key,), published, digests,
                           run.ChallengePhaseRecord.from_json(rounds["session"]), bytes.fromhex(rounds["session_id"]),
                           R.TEST_ID, setup_inputs=period.setup_inputs(p.setup_case))
    assert answer["verdict"] == "accept", answer
    assert W.verdict(r.outcomes[WIPE_CHALLENGER]["outcome"], b"wipe key")["verdict"] == "accept"
    assert r.outcomes[WIPE_PROVER] == {"outcome": {"answered": W.PARAMS.k}, "refused": None}
