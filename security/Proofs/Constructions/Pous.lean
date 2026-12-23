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
import Proofs.Constructions.Pous.PathBinds
import Proofs.Constructions.Pous.Ideal
import Proofs.Constructions.Pous.Adapter

/-!
# PoUS, proof of useful space

## Reader's map

Memory accounting by timed challenges. Setup checks that `C*`, P2's encoding of the payload, decodes to the
committed payload and publishes its Merkle root; the memory challenger asks for `k = 105` uniformly drawn blocks, one
at a time, each due within the deadline, and signs the session; the verifier checks setup and the signed session.
Section 5 of `experimental/security/README.md` states the question this answers.

* `Relation.lean`: what an accept establishes, split as `Setup` (decodes to the committed payload, root published,
  session audits that setup under the designated id and a trusted key), `Answered` (every recorded answer the
  challenged block of `C*`, on time on the challenger's clock) and `Break` (a SHA-512 collision or an LMS forgery in
  the run's own data). `Relation` is `Setup ∧ Answered`. `runCertifiesAt_iff`: the deployed `RunCertifiesAt` is this
  split, word for word.
* `Verifier.lean`: `verify`, the deployed compiled check (`RunProtocol.check SCHEMES`), and `verify_iff`: it accepts
  exactly the runs setup and the composed check accept (`AcceptedAt`), publishing `certify` of the point.
* `Decoder.lean`: `Decoder.decodeIsModel`, the deployed tree's open `DecodeIsModel`, proved: setup's decoder is
  `p2ring`'s at `φ = id`.
* `Sound.lean`, `Complete.lean`: the theorems below.
* `Ideal.lean`: `IdealKeys` and `QueryFree`, the store's idealisations for Core's count, and what holds of them.
* `Adapter.lean`: the only file that reads Core: `Core.fresh`, and each check's adapter to Core's period
  (`Core.sound_of_run` and the four below).
* `Witness.lean`: which hypotheses hold together with an accept, and the list's point.
* The family's other checks, each with its relation, soundness, completeness and Core adapter: `Setup.lean`, the
  setup check (`SetupProtocol.check`, the run check's tie); `Verdict.lean`, the memory challenger's verdict
  (`Judge.judge`, the run check's last step); `Timed.lean`, the timed audit's verdict (`TimedAudit.verdict`);
  `Signed.lean`, the signed run (`SignedRun.check`); `PathBinds.lean`, that a Merkle path binds its leaf.

Headlines:

* `sound` (no assumption): `verify p pub e = .accept out prof` gives, for every memory challenger `dev`,
  `out = certify p.point ∧ Setup … ∧ (Answered dev … ∨ Break …)`; `relation_or_break` is its last two clauses.
* `storage` (conditional): at the deployed point (`2^19` blocks of 16,448 bits, 105 challenges, 854 µs), for every
  prover strategy and every certificate `S` (bits a tick) with `S · len + S_chip + Σ cap_i · round ≤ S₀ =
  8,169,621,180` bits, the probability that the verifier accepts with no break while the device held fewer than
  `S · len` bit-ticks is at most `1% + 2^-128`, for one audit. `accepted_of_verify` makes `verify`'s accept that
  event's acceptance; `ring` is its ring-model core, and `error_eq` and `stateBound_eq` its numbers.
* `idealPermutations`: the same shape of bound, proved, for ideal permutations (`m1p`), not for P2.
* `complete`: `verify` accepts what the deployed checks accept.
* `Decoder.decodeIsModel`: what setup decodes (`P2.decodeValue`) is the ring model's `decBlock` at the identity
  labeling with the code's keys, at every width and modulus `p ≤ 2^w`.
* `Core.sound_of_run`: `relation_or_break` for an accepted run of Core's period with this check as an accounting child.
* `verify_certified`: `verify` accepts the certified honest case at the deployed point, or its data holds a collision,
  under `PrimeP16448`: `sound` is about a nonempty event.
* `certify_list`, `list_outside`, `list_refusals`, `list_rounds`, `list_drop_one`: at the point onsite's list runs
  (9 blocks, 8 challenges, 3 ms) an accept certifies nothing, no PoUS statement applies, and no bound of the argument's
  kind is below `38/100`.
* `setup_sound`, `verdict_sound` and `judge_sound`, `timed_sound` (no assumption): the setup check's, the challenger
  verdict's and the timed audit's accepts establish their relations, the last two up to a break; `verify_setup` and
  `verify_verdict`: every accept of `verify` holds an accept of the first two. `signed_sound` (no assumption): the
  signed run's accept establishes `SignedRelation`; `signed_accepts_iff` is its accept exactly.

Imported from the deployed tree: `RunCertifiesAt` and `runCertifiesAt` (`Proofs/Properties/Pous/RunAt.lean`),
`RunProtocol.check`, `accepts_iff`, `accepts_deployed` (the executable), `periodHeldDeployed`, `endToEndRingDeployed`,
`S_eq`, `εMax_toReal` (`Proofs/Pous/PeriodDeployed.lean`, `Proofs/Pous/EndToEnd.lean`), `P2SlackFamilyUncond`
(`Proofs/Pous.lean`), `honestPassesRing`, `periodHeldDeployed_certified` (`Proofs/Pous/PeriodWitnesses.lean`),
`AcceptsComplete`, `HonestSetup`, `DecodeIsModel`, `idLabeling` (`Proofs/Properties/Pous.lean`), `sigma_lt`,
`idLabeling_val` (`Proofs/Properties/Pous/SetupAccepts.lean`). `Proofs.Properties.Pous.Component` states the same step as
`verify_iff` (`runAccepts`, `runAccepts_complete`), but its elaboration runs out of memory on a 15 GB machine even
single-threaded, so `verify_iff` reads the executable's own `accepts_iff` instead.

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| no SHA-512 collision, no LMS forgery | nothing | proved: a break is an explicit witness (`Break`) |
| `P2RingAuditSecure 16446 2^20 2^64` | `storage`, `ring` | open, a conjecture (refuted at `D ≥ 32,894` and at `L ≥ 2^169`); `P2RingReducesToM1p` would give it from the `m1p` row |
| `DeviceModel` | `storage` | conditional: hardware, falsifiable by measurement |
| `DeviceModel`, `Instantiates`, the charge | `storage` | conditional; all three hold with an accept at the certified honest witness (`honest_storage`), under `PrimeP16448` or a collision |
| `Instantiates`: the strategy answers the drawn blocks on a certified coin | `storage` | conditional; it is `AnswersAreCode` (`instantiates_iff`) |
| `AnswersAreCode`: the strategy's answers at the drawn indices are the ring code's blocks | `instantiates_iff` | open; `decodeIsModel` gives it at `φ = id` and the code's keys, and at a uniform primitive it is the instantiation proper |
| `IndexCoin`: the recorded indices are the ones drawn from the coin | nothing | false of the certified honest witness (`not_indexCoin`); holds with an accept only at a challenger that runs at one coin (`zeroAudit_indexCoin`, `zeroAudit_accepts`) |
| the charge `S · len + S_chip + Σ cap_i · round ≤ S₀` | `storage` | conditional, arithmetic; holds at the honest period |
| the challenger is faithful and secret (`trusted-device`) | `storage` | conditional, carried by `Strategy`'s type |
| `P2SlackFamilyUncond`, `m1p`'s bound | `idealPermutations` | proved |
| `DecodeIsModel` | nothing: ties setup's `Decodes` to `p2ring`'s decoder | proved (`Decoder.decodeIsModel`) |
| `AcceptsComplete` (setup completeness) | `complete_of_setup` | open |
| `PrimeP16448` | `honest_storage` | open in Lean (an ECPP certificate outside Lean) |
| `AcceptsComplete` | `setup_complete` | open (see above) |
| `TimedConverse`: every document meeting the timed audit's relation is accepted | `timed_complete` | open: neither proved nor refuted |
| `PathBinds`: a leaf on an accepted Merkle path is the tree's leaf, or a node collision | `signed_leaves` | proved (`pathBinds`, `PathBinds.lean`), at every leaf count |
| `IdealKeys`, `QueryFree`: idealisations; `QueryFree` drops P2's computational content | `Core.fresh` | conditional. `IdealKeys` holds (`idealKeys_exists`); `QueryFree` with every world passing holds exactly at a state of the whole store (`queryFree_all_iff`), so not within `S₀` (`not_queryFree_deployed`) |

## For Core

The gap to `Storage.fresh`, hypothesis by hypothesis:

* `worlds`, `unique`: Core counts over a list of stores. With the deployed keys (SHA-512 of the salt, `φ = id`) a
  payload and salt fix one store, so the list has one element and the count says nothing. `IdealKeys` takes the
  stores over the whole ring model instead.
* `sound` (`Reads`): every passing answer is a function of the prover's view before the address. The deployed prover
  may compute within the deadline (`(16,446, 2^20, 2^64)` per answer), so its answer depends on the primitive.
  `QueryFree` assumes the answer is a function of the `S`-bit state, which depends on the store alone.
* `limit` (`possibilities … N`): holds at `N = 2^S` once the view is the state (`Core.fresh`). With the in-deadline
  queries counted as help, `N` would exceed the number of stores and the bound would be empty: P2's hardness is
  sequential depth, which an information count does not see. A computational counterpart of `limit` is what
  `P2RingAuditSecure` asserts.
* One address against 105: `fresh` counts one fresh uniform address per world. The deployed session asks 105, each
  after the last answer, with the state updated between rounds.
* `Rounds.pous`: no statement here. The verifier reads the challenger's signed record after the session, which is
  `Core.sound_of_run`'s round, and the challenger that runs the rounds is served Python, not a Lean spec.

What looks wrong in the executable (recorded, not fixed; the first three are theorems):

* `certify_deployed`: `certify` publishes `s_bits = S₀`, certified, not net of the charges, while `storage`'s
  `charge` needs `S · len + S_chip + Σ cap_i · round ≤ S₀`.
* `certify_small`: a store of `2^8` blocks is certified, citing the `m1p` theorem (`P2SlackFamilyUncond`), which is
  about ideal permutations, not P2; P2's ring conjectures start at `2^19` blocks.
* **`storage`'s premises don't reach the challenger's sample.** `Instantiates` reads the strategy's answers at the
  indices the coin draws, never the ones the challenger recorded (`instantiates_iff`), so the certified honest witness
  meets every premise while its challenger asks block 0 in all 105 rounds (`certified_indices`, `not_indexCoin`). What
  ties the bound to the run is `trusted-device` alone. The repair: `Instantiates` should read the ring game's indices
  off the signed session (`Drawn`'s `I j` the recorded `run.coins.indices[j]`), which puts `IndexCoin` among the
  premises and makes the challenger's sampler, not the strategy's answers, carry the coin.
* The error is `1%` per session, one audit, not pooled over a monitoring period.
* **The signed run's key signs two kinds of message under one role**, setup records beside sessions, while the device
  model (`Challengers`, `Signed`) gives a key sessions only. Checked: the two are separated, a setup record's message
  is never a session's but by a SHA-512 collision (`setup_record_not_session`), so `SignedByDevice`'s forgery disjunct
  is still an LMS forgery or a collision. `Signed` should still list setup records, so the model is the device's.
* **No configuration runs the point `storage` is about.** Onsite's list runs this check, and `sound` holds at every point, but
  `onsite_list.toml` sets 9 blocks and 8 challenges, and `onsite_full.toml`, which `verity run` refuses, 320 challenges.
  At the list's point an accept publishes `certified` false and 0 bits (`certify_list`), and even the registered
  certificate's gate refuses it twice (`list_refusals`).
-/
