import constructions.Network.Protocol
import constructions.Network.Honest
import constructions.Network.Sound
import constructions.Network.Headline
import constructions.Network.Count
import constructions.Network.Instance
import constructions.Network.Open

/-! # Network accounting, by attested records

The construction is the check of one period, the one network check a deployed configuration runs
(`NetworkVerifier.Period.protocol.check`, onsite's `communication`). Not carried over: the records
check (no configuration runs it, nothing reads it), the rows audit (only the relay launches it), the
span check (a development composite reads it for the wipe's count; the period does not).

## (i) What is fixed before what

1. `Params`, before any message: the attester's keys, each with its session and first window, the
   period's windows, the schedule's digest, the units of a window's audit.
2. The report, by the attester, having read no message: for each window a certificate of each of the
   link's three records, and for ingress and egress the signed head of the rows' root.
3. The declaration, by the prover, having read the report: a registration for each window, naming
   the report's roots under the window's domains, and one for each compute audit.
4. The audits' coins, after the declaration; the check does not read them.
5. The answers, by the prover; the verdict on the report, the declaration and the answers.

`graph` (`Protocol.lean`) is these turns, from Core's actions; Core lacks no primitive. Core's
`Rounds.network` has the declaration first, which cannot express registrations that name roots the
attester signed. After the report the prover still chooses which roots each registration names, and
every answer.

## (ii) What acceptance establishes

What limits any claim today (`NetworkVerifier/Period.lean`):

* It opens no record (`rowsExecutionPhaseCheck`, `certifiesOn`): a certificate's digest is compared
  with nothing, so the three certificates show only that the key signed some digest for that end
  and window. No count of cells, no status, no traffic compared with a declared value.
* It verifies no answer it reads (`answered`; `Open.lean`, `Audited`).
* Its verdict does not read the jitter bound (`check`; the bound enters `Scan.terms` alone).
* It accepts at most one window a period (`scanStartChecks`).
* Only this check is run by a configuration. A relay run is covered by the rows audit only where
  its result says the Lean check accepted. Nothing in a run marks when the traffic happened.

Each line is ONE execution unless marked. A break is data of the run, returned: `Device.broken` computes
it from the report's own rows and the transcript of what the attester signed, and it holds (`Broken`):
the report's signature verifies on a head the attester did not sign; or the attester signed that head
as a record's digest, or as the head of other rows. That some collision exists is no break.

* `accepted_strategy`. Any prover, playing any party but the verifier: an accepted run is the five
  deliveries in the order of (i), and `accepts` holds of its three messages. No assumption.
* `attested`. For each window and for ingress and egress: the attester signed, under the picked
  entry's key and session and the window's number, rows whose commitment is the root the report signs,
  which the window's registration names under that window's domain; or a break. Error 0; no trust taken.
* THE HEADLINE, `payload`, any prover. One accepted period, each window: any rows that open the ingress
  root the report signs are, tick by tick, the bits that entered the devices behind the link; or they
  and the rows the device saw are a collision, that pair; or the report's ingress rows give a break.
  Error 0; nothing here bounds how often a break is returned. Its hypotheses, by kind:
  - breaks returned: the attester's signature, the rows head, the rows' commitment;
  - trust in the attester's device (`Device.Honest`: the rows it signs are the rows it saw);
  - hardware: `Device.Observes` (row j is the link's bits at that row's tick), Core's `Mediated`, `Fits`.
  `ingress`, under the same: that root commits the rows the device saw. Egress has `attested` alone.
* `payloads`, a PAIR of executions: with one ingress root in a window, both received the same bits there;
  or a break of either, or the two devices' rows are a collision. With two roots nothing follows.
* `Satisfiable.lean`, at two-bit digests: the hypotheses hold with no break at two payloads (`distinct`);
  the conclusion fails of a refused report (`refused`); each cheat returns its break (`cheats`, `opened`).
* `leak`, `secrets`. COUNT: if a covert sender's secret is fixed by the schedule of cells, the
  lengths, the starting state and each window's observation (`Explained`), each within its term's
  count (`Counted`), the secret takes at most 2^K values. Both are a `Prop` still to be proved, as is a
  window's error, a count over the audit's coins (`WindowError`).
* `Honest.lean`, `Instance.lean`: honest, rejected and forged runs, and K at 9,600 connections, evaluated.

## (iii) How Verity uses it

`payload` is for an audit whose extractor gives the rows its registration's root opens to: they are the
link's bits, or the run gives a break. No theorem reads it yet. `payloads` gives the `payload` premise of
`Verity.Pebbling.coverage`, the ingress roots as `net`, only on a family with no break and no two
executions in collision: at most one payload a sequence of roots. The first missing hypothesis is
`Device.Observes` for a real attester: a deployed row is a bucket's cells, not one tick's bits.

The deployed check refines this one (`security/Proofs/Constructions/Network/Refines.lean`, `refines`),
and the K it publishes is this one's (`published_K`). The converse fails by the clauses on the
registrations' format that are not carried: the scan's wiring to the compute audits, its state and
start, its ok bits, the class circuit. -/
