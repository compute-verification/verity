import Proofs.Constructions.Pous.Relation
import Proofs.Constructions.Pous.Verifier
import Proofs.Constructions.Pous.Decoder
import Proofs.Constructions.Pous.Sound
import Proofs.Constructions.Pous.Complete
import Proofs.Constructions.Pous.Witness
import Proofs.Constructions.Pous.Setup
import Proofs.Constructions.Pous.Verdict
import Proofs.Constructions.Pous.Timed
import Proofs.Constructions.Pous.Signed
import Proofs.Constructions.Pous.Ideal

/-!
# PoUS, proof of useful space

## (i) The problem

Before any challenge: a payload `W` and a setup salt, which determine the **encoded memory** `C*` (P2's encoding,
`2^19` blocks of 16,448 bits at `Run.DEPLOYED`); the declaration (`Declaration`: the check's point, session id and trusted
keys, and setup's public outputs, among them `C*`'s Merkle root); and the attester's coins and the coin tree committing
its addresses, which it keeps. Drawn: `k` addresses, each uniform on the blocks (a SHA-512 stream of the attester's fresh
bytes, `sampleIndices`), sent one at a time, each after the last reply. The prover chooses its **retained state** (any
information derived from `W`, the salt and `C*`, compressed or not, which need not be `C*`) and its strategy: each reply is
a function of the addresses delivered so far (`Rounds.Execution.Strategy`); the declaration reaches none of its turns. The
graph is `Rounds.pous` with the deployed `RunProtocol.check` as its final test (`Algorithm.lean`).

## (ii) What acceptance establishes

* `pous_accepted` (one execution; no assumption): the run is its messages in order, every probe passed the attester's
  test, and the deployed check accepted the decoded declaration and evidence.
* `sound`, `relation_or_break` (one execution; an explicit break exhibited): setup decodes `C*` to the committed `W`, and
  the session's recorded answers are `C*`'s blocks on time, or a SHA-512 collision or LMS forgery is in the run's data.
* `accepted_answers` (one execution; trust in the attester: `OnlySession`; else an explicit break): each reply is `C*`'s
  block at its address, within the limit on the attester's clock.
* `one_memory` (two executions; an explicit break): one declaration opens one `C*`, or a collision.
* `strategy_answers`, `strategy_one_memory` (every execution of one strategy; `OnlySession`; an explicit break): the
  reply in probe `j` is `σ` of the first `j + 1` addresses and the block of one `C*` at address `j`, the same `C*` for
  every address sequence.
* `Honest.lean` (one execution, by evaluation): an honest run is accepted and `OnlySession` holds of it; a wrong block
  and a late reply are refused.
* `storage` (a probability over executions: `1% + 2^-128` an audit, at `Run.DEPLOYED`): a restriction on the prover's
  computation, not acceptable in a headline: the prover is a `Strategy` whose answers are programs of the ring model
  (key queries and ring operations on the primitive only), the setting of `P2RingAuditSecure`; still to be proved:
  `P2RingAuditSecure` (a conjecture), `Instantiates` (`AnswersAreCode`); trust in the hardware: `DeviceModel`'s time and
  state bounds; trust in the attester; arithmetic: the charge.
* `idealPermutations` (a probability over executions; an idealized primitive: ideal permutations, `m1p`, not P2).

Acceptance establishes nothing about how many bits the prover retained, nor about what it could compute or receive
between an address and the deadline. Core's count (`Space.fresh`) gives no positive bound: payload and salt determine
one `C*`, so the set of worlds it counts over has one element (`IdealKeys` and `QueryFree`, `Ideal.lean`, are
idealizations, not consequences of acceptance).

**The missing claim.** For every payload and salt, every `S`, `Q`, `L`, `R`, and every prover whose retained state is at
most `S` bits and which, between receiving an address drawn uniformly and the deadline, performs at most `T` steps of any
computation on a stated machine and receives at most `R` bits: the probability over the address that it replies with
`C*`'s block there is at most a stated `ε(S, T, R)`. Separately, the hardware statement that turns the deadline into
those bounds: a device answering within `Δ + RTT` on the attester's clock performs at most `T` steps and receives at most
`R` bits in that interval (`DeviceModel` states the time half for ring-model programs only).

## (iii) How Verity uses it

`storage` (`Pous.Period.SecurityProofs.periodHeldDeployed`) is the Lean application, at `Run.DEPLOYED`, which no
configuration runs (`certify_list`). For Core's count the first missing hypothesis is `sound` of `Space.fresh`: every
passing reply is a function of the retained state (`QueryFree`), which holds only at a state of all of `C*`
(`queryFree_all_iff`, `not_queryFree_deployed`).

Known ambiguity: the served run summary (`verity/protocols/accounting/memory/pous/prover/weight_store.py`, `details`)
publishes `certified: true` from `period.certify`, which reads as three claims: the check passed (established for the
run); a bound holds under the P2 encoding's stated assumption (`storage`, and from `2^8` blocks only `m1p`'s, by
`certify_small`); the bound applies to this implementation (not established).
-/
