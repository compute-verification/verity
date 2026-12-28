import Proofs.Constructions.Network.Relation
import Proofs.Constructions.Network.Verifier
import Proofs.Constructions.Network.Sound
import Proofs.Constructions.Network.Rows
import Proofs.Constructions.Network.Leak
import Proofs.Constructions.Network.Complete
import Proofs.Constructions.Network.RowsComplete
import Proofs.Constructions.Network.Span
import Proofs.Constructions.Network.SpanSound
import Proofs.Constructions.Network.Graph
import Proofs.Constructions.Network.Attested
import Proofs.Constructions.Network.Premises
import Proofs.Constructions.Network.Example

/-!
# Network accounting

## Reader's map

**Four deployed executables check the attester's records. No Lean composes their verdicts.**

| Executable | Who runs it | What it compares the traffic with | Here |
|---|---|---|---|
| `network-records` (`Records.protocol`) | tests alone, through `Audit` (`verity/protocols/accounting/network/verifier/lean_audit.py:281`) | the schedule the prover declares | `sound` |
| `network-rows` (`RowsAudit.protocol`) | the relay's check (`relay_check.py:102`); no configuration lists it | the lane schedule the traffic itself shows | `rows_sound` |
| `network-period` (`Period.protocol`) | onsite's `communication` entry (`verity/protocols/onsite/verifier/lean/CoreOnsite.lean:100`) | nothing: it reads no frame. It compares registrations, certificates and one-stage answers, and publishes `K`, a bound in bits on what a covert sender moves | `period_facts`, `secrets_le` |
| `network-span` (`Span.protocol`) | `onsite-counted` alone, the development composite, as `hostSpan` (`verity/protocols/onsite/verifier/lean/CoreOnsiteComposition.lean:256`) | nothing: it reads no frame. It counts the capacity of the execution phases between two marks | `span_sound`, `span_bits`, `wipe_of_span` |

So `sound`, the theorem about declared traffic, is about a check only tests run, and `rows_sound` is about the one the
relay runs. Neither relation gives the other (`rows_not_relation`, `relation_not_rows`): the rows check reads no declaration,
and the records check no schedule and no ingress content. The attester sits on a unit's links, records what it releases
bucket by bucket, and signs each window's record.

* `Relation.lean`: `Relation`, what an accepted records check means of the traffic; `Device`, the attester, and the two
  assumptions about it.
* `Verifier.lean`: the records and period checks; `Certifies`, the certificate clause the records and rows checks
  share; `records_accepts_iff`, `period_accepts_iff`, `period_facts`; `jitter_unread`, `answersVerified_vacuous`.
* `Sound.lean`: `sound`, `traffic`, `bits_out`, `patterns_le`, and the two limits `content_free`, `unsigned_any_key`.
* `Rows.lean`: the rows check: `rows_accepts_iff`, `RowsRelation`, `rows_sound`, `explained`, `rows_explained`.
* `RowsComplete.lean`: `rows_complete`, `two_runs`, `rows_not_relation`, `relation_not_rows`.
* `Span.lean`: the span check: `span_accepts_iff`, `count_marks_only`, `sized_of_commitmentOf`, `long_link_refused`,
  `span_countRan`, `spanCovers`, `wipe_of_span`.
* `SpanRows.lean`: `rows_form`, the row domains and heads of the witness span's two phases.
* `SpanSound.lean`: `span_sound`, `span_bits`, `complete_weaker`, `span_witness`, `count_is_capacity`.
* `Leak.lean`: `secrets_le`, `accepted_secrets_le`, `window_error`, `default_floor`.
* `Complete.lean`: `complete`, `witness`, `unsigned_accepted`, `period_witness`.
* `Graph.lean`: the records check as Core's graph `Rounds.network` (`attested`), and that an accepted run is an accept of the
  deployed check on the run's own two messages (`attested_accepted`). It and `Example.lean` read no Mathlib.
* `Attested.lean`: `sound`, `traffic` and `bits_out` for an accepted run of the graph: `attested_sound`,
  `attested_sound_direct`, `attested_traffic`.
* `Premises.lean`: the premises on the attester hold together: `premises_met`, `premises_met_run`.
* `Example.lean`: an accepted and a rejected run of the graph, by evaluation.

Headlines:

* `sound` (**conditional** on the attester; error 0): if the records check accepts and every published record is
  signed, then at every bucket each egress link released the declared schedule's row and every boundary link was
  complete, or two named strings of the run collide under SHA-512. `relation_iff_accepted` makes this
  `NetTiming.Accepted`, which the leak theorems take.
* `bits_out`: then at most `min(#declared frames, W·T·r) · 8B` bits left on each egress link in the unit, a prefix of
  the declared frames in order (`traffic`).
* `rows_sound` (**conditional** on the attester; error 0): if the rows check accepts, then some lane schedule within
  the registered limits is what crossed the link, cell for cell, every status is complete and what arrived is that
  schedule's ingress, or two named strings collide. It needs no `AllCertified`: the check refuses an unsigned record.
* `rows_not_relation` and `rows_explained`: the gap between the two relations is the order of the quantifiers. Under
  one key, whatever opening is named first, some accepted run of an honest attester is not that opening's; and every
  accepted run is some opening's, read off its own traffic, as any left-packed traffic is (`explained`). So `traffic`
  and `bits_out` hold of a rows run only at an opening that says what the traffic was.
* `relation_not_rows`: nor does `Relation` give `RowsRelation`. The records check accepts a unit, given its parameters
  digests, whose frame is no cell: it holds the traffic to the opening and to no schedule.
* `span_accepts_iff` (**unconditional**): the span check accepts exactly two authentic marks in order and every
  execution phase from the first's to the second's plus the tail, each certified; and what it publishes is a function
  of the marks' phases and the schedule, not of any traffic.
* `wipe_of_span` (**conditional** on the device): the deployed `wipeCountTied` on the deployed count. Two of the
  antecedents it took are proved, `CountRan` (`span_countRan`: with a collision or a forgery as its explicit break) and
  `SpanCovers` (`spanCovers`). The upper bound on bits that is left rests on `SentWithinCapacity`, and uses the two
  marks and nothing else the check verified.
* `span_sound` and `span_bits` (**conditional**; error 0): what the phase certificates add. Every bucket of the span
  and its tail was recorded complete, on the link and its fails record; and if a complete record holds everything that
  left (`Carries`), at most `egress_bits` left. This is the other way to the same bound, with an assumption on the
  attester's records in place of one on the link's rate.
* `count_marks_only` and `count_is_capacity`: the published `egress_bits` is fixed by the marks' phases and the
  schedule, whatever the phase certificates and row heads. Beside one accepted span with an honest attester's
  certificates, given its rows' digests, stand devices that sent nothing and that sent the whole count, both within
  `SentWithinCapacity`, and one past it that sent more than was published. So that premise can't be dropped.
* `complete_weaker`: `span_sound`'s relation is part of `Relation` and of `RowsRelation` and gives neither.
* `period_accepts_iff` (**unconditional**): the period check accepts exactly when the sizes match and it has no
  finding. `period_facts` says what that holds, in deployed predicates; an accepted period is at most one execution
  phase.
* `secrets_le` (**conditional**): under an accepted period, the secrets whose every window is good number at most
  `2^K`. `accepted_secrets_le` says it of accepted runs under the gap `Run.AcceptedHeld`. `window_error` is the
  probability, one window at a time, that the leak relation fails on an accept: `δ`, the proof system's error and two
  collision terms.
* `attested_sound`: the same as `sound` for an accepted run of the graph, on the declaration and the report of that run.
  `attested_sound_direct`: where the attester delivers its own report, `Device.Signed` stands for `AllCertified` and
  `Device.Unforged`.
* `complete`: an honest signed unit is accepted by the records check. `rows_complete`: an attester that signs what it
  saw meets `rows_sound`'s premises, and the rows check accepts it where the rows audit passes. `two_runs` are two such
  runs, with no premise left.

Parsers: all four executables answer through `Core.Protocol.answer`, which reads JSON with the total
`Flock.JsonParse.parse`, and commitments as binary (`Flock.Reader`). Every theorem here is on the parsed values.

Where Lean stops: the relay is Python. What its key signs enters as `Device.log`, and that a signed record is what
crossed the link is `Device.Honest`. That no traffic passes beside it is `Mediated`, which no deployed check tests.

Not shown:

* That less than the count left: the count is the capacity of the phases, whatever crossed, so an idle span is charged
  in full.
* That `sent` counts what leaves outside the attester's frames, or before the start mark reached it: `Carries` and the
  marks' own handling are the device's.
* That an accepted period is one whose windows are good, or that `K` covers the run: `AcceptedHeld` and `Counted`.
* That a rows run's cells are what the engine served, or are in the id form: the check's own docstring leaves the form
  out.
* Anything of a unit's ingress content, by the records check: it asks one complete record a window and compares nothing
  in it.
* A leak bound from the records check or the rows check alone. `patterns_le` counts openings, and `content_free` shows
  any `8B` bits pass under an opening that fits.
* That the premises hold together at a run with a signed execution phase: `witness` is a unit of raw records, given its
  parameters digests, and `period_witness` a period of no execution phase. A period with one is the deployed tree's
  open `RowsExecutionPhaseAccepted`.

Imported from the deployed tree: the four checks and the rows audit; `Properties.NetworkRecords` and its proofs;
`Properties.NetworkPeriod` and its proofs; the head, tree and message bindings (`Proofs.Properties.Certifier.Check`);
the counting and leak theorems (`Proofs.Certifier`).

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| no SHA-512 collision | nothing | proved: a break is an explicit pair among the run's strings (`Collides`) |
| `Device.Honest`: the attester watched every bucket and signed only true records | `sound`, `rows_sound` | conditional (`trusted-device`, and its placement on the links) |
| `Device.Unforged`: a published signature that verifies on the message its certificate names is the attester's | `sound`, `rows_sound` | conditional (LMS) |
| `RowsDevice.Honest`: `Device.Honest` on the relayed link, and its ingress records are of what arrived | `rows_sound` | conditional (`trusted-device`); `two_runs` meets it |
| `AllCertified`: every published record is signed | `sound` | conditional, on the published records; the records check does not ask it. The rows check does |
| `Run.Trusted`: the attester runs its code | `secrets_le`, `window_error` | conditional (`trusted-device`) |
| `CommitmentScheme.Binds`: the trace's commitment binds | same | conditional |
| `Run.Shaped`: partitions, caps, a decoder | same | conditional: the run's own shape |
| `Compiled.KS` | same | open in the lock |
| `Run.Registers` (`CertifierRegisters`) | `secrets_le` | open in the lock |
| `Run.Counted`: the check's numbers are at least the run's | `secrets_le` | open: caps, jitter and `free` are the caller's, the counts of incorrect blocks unverified answers' |
| `Run.AcceptedHeld`: accepted windows hold the registered values, with bounded jitter | `accepted_secrets_le` | open |
| `Agrees`: the device runs the check's schedule at its capacity, with 64-byte salts and messages | `span_countRan`, `wipe_of_span` | conditional (`trusted-device`) |
| `SentWithinCapacity`, `MarksOnce`, the stamp is the device's code | `wipe_of_span` | conditional: the deployed tree's, on the device |
| `SpanDevice.Honest`: `Device.Honest` on both egress records, and it certifies only complete ones | `span_sound` | conditional (`trusted-device`); `span_witness` meets it |
| `Carries`: a complete record holds everything that left in its bucket | `span_bits` | conditional, on the device |
| `Device.Signed`: the report holds only records the attester signed | `attested_sound_direct` | conditional (`trusted-device`); `premises_met_run` meets it, given the parameters digests |

## For Core

What looks wrong (recorded, not fixed):

* **The check that compares traffic with a declaration is not one that runs.** Onsite's list has the period check
  (`CoreOnsite.lean:100`); the relay runs the rows check (`relay_check.py:102`); the records check has only
  `lean_audit.py:281`, which tests call. The rows check can't stand in for it (checked: `rows_not_relation`): it takes
  no declaration, so a relay's accept bounds how traffic is shaped and not what it says. No Lean composes the four.
* **The relay accepts with the rows check not run** (`relay_check.py:102-137`). Only `relay_check` calls it, and accepts where
  its Python check does and the rows check didn't refuse: an executable that isn't built (`absent`) and a run outside its
  scope (`not-covered`: a `max_tokens_cap`, another egress form) add no problem. So `rows_sound` covers a relay's run only
  where its result says `lean: accepted`.
* **The span check publishes a capacity, and its certificates add nothing to the wipe's bound** (checked:
  `count_marks_only`, `count_is_capacity`). `wipe_of_span` rests on `SentWithinCapacity`; the marks only fix which
  phases are counted. The phase certificates give `Complete` (`span_sound`), which bounds bits only under `Carries`
  (`span_bits`), and no theorem of the deployed tree takes either. The row heads enter no theorem past
  `span_accepts_iff`.
* **`Span.paramsOf` admits link names no span can be accepted on** (checked: `long_link_refused`): it takes up to
  65,535 bytes, and a mark's certificate holds the name with `-marks`, six bytes more, behind a two-byte length. A name
  of 65,530 bytes or more is refused at every span, so this costs an honest run and no soundness.
* **The period check does not verify the answers it reads** (checked: `answersVerified_vacuous`). The deployed open
  `AnswersVerified` is false as soon as one accepted period has an answer. The host must run the one-stage verifier.
* **The jitter bound is the caller's** (checked: `jitter_unread`): the verdict is the same at any, and at 1 `K`'s
  jitter term is 0. `free`, each audit's count of unregistered inputs, is the caller's too, and `K` adds it as given.
* **Unsigned records are accepted, under any key** (checked: `unsigned_any_key`, and `unsigned_accepted`, a unit of raw
  records with an empty key).
* **`K` has a large floor** (checked: `default_floor`): 249,600 bits for one execution phase of a minute at the default
  schedule, from the schedules' and the cells' terms alone, which are the same count taken twice.
* **The published `eps` is the `δ` part only.** The knowledge error and the two collision terms of `window_error` are
  in no published number, as the check's docstring says.
* **The records check does not establish that the declaration came before the traffic.** Its opening, the declared frames and
  clock syncs, is evidence given beside the records at check time. The graph puts the opening in the declaration, before
  the report, and holds no event for the traffic, so it says nothing of which came first either.
-/
