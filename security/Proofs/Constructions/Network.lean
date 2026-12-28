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
# Network accounting by attestation

An attester watches the links of a unit and reports what crossed them; the verifier compares the report with what the
developer declared. The graph is `attested` (`Graph.lean`), an instance of `Rounds.network` whose test is the records check.

## What can be claimed today

* The records check (`Records.lean:410`), the one this graph runs, is not deployed: only tests call it.
* The deployed period check (`Period.lean:1212`) compares no traffic, does not verify the one-stage answers it reads
  (`answersVerified_vacuous`), and its verdict ignores the jitter bound (`jitter_unread`).
* The records check accepts unsigned records, under any key (`unsigned_any_key`).
* Nothing establishes that the declaration preceded the traffic.

## (i) What is fixed before what

1. Before any message: the parameters `p` (links, windows, grids, allowed clock syncs, the attester's key and session).
2. The declaration, by the developer: each egress link's sequence of frames and one clock sync per window.
3. The report, by the attester: records, each with its signature if it has one. The attester's turn reads no message.
4. The verdict, on the declaration and the report.

No event marks the traffic, so 2 before 3 does not put the declaration before the traffic. The deployed check fixes less:
it takes the declared frames and syncs beside the records, at check time.

## (ii) What acceptance establishes

Every line is about ONE execution, but `secrets_le` (a set of runs, one for each secret) and `window_error` (a probability). An "explicit break" is two different named strings
of the run with one SHA-512 digest. "Trust" is a hypothesis on the attester's device.

* `attested_accepted`: the deployed check accepted the values decoded from the run's own two messages. No assumption.
* `attested_sound`: the traffic the attester saw is the declared traffic, and every link's status was complete; or an explicit
  break. Trust: `AllCertified` (every record is signed; acceptance does not give it), `Device.Honest` (it saw every bucket and
  signed only true records), `Device.Unforged` (no published signature is forged, which also rests on LMS).
* `attested_sound_direct`: the same where the attester delivers its own report. Trust: `Device.Honest`, `Device.Signed`.
* `attested_traffic`: on each egress link the frames seen are the first of the declared sequence, in order, and their bits are
  bounded by the declared frames and by the slots; or an explicit break. Trust: as `attested_sound`.
* `premises_met_run`: the hypotheses of `attested_sound_direct` hold together at an accepted run. Still to be proved: that the
  unit's two parameters digests form.
* No idealized primitive is used. Not established: traffic the attester did not see, what an ingress link carried, or any
  bound on what the declared payloads leak (`content_free`).

The related checks, none an instance of this graph, for none compares traffic with a declared value:

* Period (`period_accepts_iff`, `period_facts`): the registrations, certificates and answers agree. No assumption.
  `secrets_le`: at most `2^K` secrets have every window good. Trust: `Run.Trusted`. Still to be proved: `Run.Registers`,
  `Compiled.KS`, `Run.Counted`. Also taken: `Run.Shaped`, and `CommitmentScheme.Binds`, that the commitment binds. That an
  accepted window is good is still to be proved (`Run.AcceptedHeld`). `window_error`: a PROBABILITY, for one window, that it
  accepts and the leak relation fails at the extracted witness, over the prover's, verifier's and extractor's coins; it takes
  the same hypotheses but `Run.Registers` and `Run.Counted`, and that the statement is in scope (`ScopeAcc`).
* Span (`span_accepts_iff`): two authentic marks, and certificates for each phase between them and a tail. No assumption.
  `span_sound`: those phases were recorded complete, or an explicit break. Trust: `SpanDevice.Honest`, `SpanDevice.Unforged`.
* Rows (`rows_sound`): the traffic is some allowed lane schedule's, or an explicit break. Trust: `RowsDevice.Honest`,
  `Device.Unforged`. The relay runs it (`relay_check.py`), and accepts also where its executable is absent.

## (iii) How Verity uses it

`Verity.Pebbling.ingress` turns a report of one directed link's values at a tick into all the values that entered the
devices behind it at that tick. It needs the report to be those values, `Fits` and `Mediated`.

The first missing hypothesis is the correspondence from buckets to ticks: that the row seen in a bucket is the sequence of
bits the link delivered over that bucket's ticks, padding included. `ingress` speaks of a tick and `Relation` of a bucket, so
without it our conclusion is not even a statement about `ingress`'s report. `Fits` (the run respects the link rates) and
`Mediated` (no other route enters those devices) come after: they are about the hardware, and no check here tests them.
The devices are those an egress link enters. For arrivals at the unit itself the records check compares no content.
-/
