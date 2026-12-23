import Proofs.Constructions.Network.Relation
import Proofs.Constructions.Network.Verifier
import Proofs.Constructions.Network.Sound
import Proofs.Constructions.Network.Leak
import Proofs.Constructions.Network.Complete
import Proofs.Constructions.Network.Adapter

/-!
# Network accounting: the reader's map

**Two deployed checks read the attester's records, over different inputs. Onsite's list runs only the second, and no Lean
composes them.**

* the **records check** (`network-records`, `NetworkVerifier.Records.protocol.check`) compares each egress record with the
  schedule the prover declares. Its launcher, `Audit` (`verity/protocols/accounting/network/verifier/lean_audit.py:281`),
  is called by tests alone: the relay's own check runs a third program, `network-rows` (`RowsAudit`), which this package
  does not cover.
* the **period check** (`network-period`, `NetworkVerifier.Period.protocol.check`) is onsite's `communication` entry
  (`verity/protocols/onsite/verifier/lean/CoreOnsite.lean:100`). It sees no frame: it compares registrations, certificates
  and one-stage answers, and publishes `K`, a bound in bits on what a covert sender moves.

So `sound`, the theorem about traffic, is about a check no configuration runs. The attester sits on a unit's links,
records what it releases bucket by bucket, and signs each window's record.

## The files

* `Relation.lean`: `Relation`, what an accepted records check means of the traffic; `Device`, the attester, and the two
  assumptions about it.
* `Verifier.lean`: the two checks; `records_accepts_iff`, `period_accepts_iff`, `period_facts`; `jitter_unread`,
  `answersVerified_vacuous`.
* `Sound.lean`: `sound`, `traffic`, `bits_out`, `patterns_le`, and the two limits `content_free`, `unsigned_any_key`.
* `Leak.lean`: `secrets_le`, `accepted_secrets_le`, `window_error`, `default_floor`.
* `Complete.lean`: `complete`, `witness`, `unsigned_accepted`, `period_witness`.
* `Adapter.lean`: the only file that reads Core: `sound_of_run`, `carries`, `arrivals`, `arrivals_length`.

## Headlines

* `sound` (**conditional** on the attester; error 0): if the records check accepts and every published record is signed,
  then at every bucket each egress link released the declared schedule's row and every boundary link was complete, or two
  named strings of the run collide under SHA-512. `relation_iff_accepted` makes this `NetTiming.Accepted`, which the leak
  theorems take.
* `bits_out`: then at most `min(#declared frames, W·T·r) · 8B` bits left on each egress link in the unit, a prefix of the
  declared frames in order (`traffic`).
* `period_accepts_iff` (**unconditional**): the period check accepts exactly when the sizes match and it has no finding.
  `period_facts` says what that holds, in deployed predicates; an accepted period is at most one execution phase.
* `secrets_le` (**conditional**): under an accepted period, the secrets whose every window is good number at most `2^K`.
  `accepted_secrets_le` says it of accepted runs under the gap `Run.AcceptedHeld`. `window_error` is the probability, one
  window at a time, that the leak relation fails on an accept: `δ`, the proof system's error and two collision terms.
* `Core.sound_of_run`: the same as `sound` for an accepted run of Core's period with this check as an accounting child, on
  the declaration and the attester's message in that run's own history.
* `complete`: an honest signed unit is accepted by the records check.

## Every remaining assumption

| Premise | Status | Where | Used by |
|---|---|---|---|
| `Device.Honest`: the attester watched every bucket and signed only true records | **assumption** (`trusted-device`, and its placement on the links) | `Relation.lean` | `sound` |
| `Device.Unforged`: no signature the run published is a forgery | **assumption** (LMS) | same | `sound` |
| SHA-512 collisions | not assumed: an explicit pair among the run's strings | `Collides` | `sound` |
| `AllCertified`: every published record is signed | a condition on the published records, which the records check does not ask | `Sound.lean` | `sound` |
| `Run.Trusted`: the attester runs its code | **assumption** (`trusted-device`) | `Leak.lean` | `secrets_le`, `window_error` |
| `Run.Registers` (`CertifierRegisters`), `Compiled.KS` | **open** in the lock | same | `secrets_le`; `KS` also `window_error` |
| `CommitmentScheme.Binds` | **assumption** (the trace's commitment binds) | same | `secrets_le`, `window_error` |
| `Run.Shaped` | the run's own shape: partitions, caps, a decoder | same | `secrets_le`, `window_error` |
| `Run.Counted`: the check's numbers are at least the run's | **open**: caps, jitter and `free` are the caller's, the counts of incorrect blocks unverified answers' | same | `secrets_le` |
| `Run.AcceptedHeld`: accepted windows hold the registered values, with bounded jitter | **open** | same | `accepted_secrets_le` |
| `Core.Observes`: the attester's rows are the link's bits, at its clock, padding included | **open** | `Adapter.lean` | `carries`, `arrivals` |
| `Mediated`, `Fits` | Core's premises on the hardware; no deployed check bears on them | Core | `arrivals` |

**Where Lean stops.** The relay is Python. What its key signs enters as `Device.log`, and that a signed record is what
crossed the link is `Device.Honest`. That no traffic passes beside it is `Mediated`, which no deployed check tests.

## What this does not show

* That an accepted period is one whose windows are good, or that `K` covers the run: `AcceptedHeld` and `Counted`.
* Anything of a unit's ingress content: the records check asks one complete record a window and compares nothing in it.
* A leak bound from the records check alone. `patterns_le` counts openings, and `content_free` shows any `8B` bits pass
  under an opening that fits.
* That the premises hold together at a run with a signed execution phase: `witness` is a unit of raw records, given its
  parameters digests, and `period_witness` a period of no execution phase. A period with one is the deployed tree's open
  `RowsExecutionPhaseAccepted`.

## For Core: what looks wrong (recorded, not fixed)

* **The check that compares traffic with a declaration is not the one that runs.** Onsite's list has the period check
  (`CoreOnsite.lean:100`); the records check has only `lean_audit.py:281`, which tests call. No Lean composes them.
* **The period check does not verify the answers it reads** (checked: `answersVerified_vacuous`). The deployed open
  `AnswersVerified` is false as soon as one accepted period has an answer. The host must run the one-stage verifier.
* **The jitter bound is the caller's** (checked: `jitter_unread`): the verdict is the same at any, and at 1 `K`'s jitter
  term is 0. `free`, each audit's count of unregistered inputs, is the caller's too, and `K` adds it as given.
* **Unsigned records are accepted, under any key** (checked: `unsigned_any_key`,
  and `unsigned_accepted`, a unit of raw records with an empty key).
* **`K` has a large floor** (checked: `default_floor`): 249,600 bits for one execution phase of a minute at the default
  schedule, from the schedules' and the cells' terms alone, which are the same count taken twice.
* **The published `eps` is the `δ` part only.** The knowledge error and the two collision terms of `window_error` are in no
  published number, as the check's docstring says.
* **Core's count is the link's rate** (checked: `arrivals_length`): with padding on the wire each bucket delivers `r · 8B`
  bits whatever was declared, so the declared frames lower no count of delivered bits.
* **Core's `Rounds.network` has one message**, the attester's. The deployed run also needs the prover's opening or answers,
  so the statement must carry them (`Core.check`).

**Imported from the deployed tree**: both checks; `Properties.NetworkRecords` and its proofs; `Properties.NetworkPeriod`
and its proofs; the head, tree and message bindings (`Proofs.Properties.Certifier.Check`); the counting and leak theorems
(`Proofs.Certifier`).
-/
