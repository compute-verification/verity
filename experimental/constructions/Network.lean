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

`graph` (`Protocol.lean`) is these turns, from Core's actions; Core lacks no primitive. A finding
for Core: `Rounds.network` has the declaration first, which cannot express registrations that name
roots the attester signed. That order would bind the prover to its registrations before it sees the
report; nothing in the deployed check depends on it, which takes both at check time. After the
report the prover still chooses which roots each registration names, and every answer.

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

Each line is ONE execution unless marked COUNT. A break is exhibited: `Break` (a signature verifying
under a listed key on a digest the attester did not sign; a record's digest it signed that is a rows
head; two heads with one digest), or two sequences of rows with one commitment.

* `accepted_strategy`. Any prover, playing any party but the verifier: an accepted run is the five
  deliveries in the order of (i), and `accepts` holds of its three messages. No assumption.
* `attested`. For each window and for ingress and egress: the attester signed, under the picked
  entry's key and session and the window's number, rows whose commitment the window's registration
  names under that window's domain; or a `Break`. Error 0; no trust taken.
* `ingress`, `payload` (the headline). Trust in the attester's device (`Device.Honest`: the rows it
  signs are the rows it saw). Hardware: `Device.Observes` (row j is the link's bits at that row's
  tick), Core's `Mediated` and `Fits`. Then the ingress root commits the bits that entered the
  devices behind the link, tick by tick, and two accepted periods with the same ingress roots
  received the same bits; or a break. Error 0. Egress has `attested` alone.
* `leak`, `secrets`. COUNT: if a covert sender's secret is fixed by the schedule of cells, the
  lengths, the starting state and each window's observation (`Explained`), each within its term's
  count (`Counted`), both still to be proved, the secret takes at most 2^K values. `WindowError`
  states a window's error as a count over the audit's coins; its proof is not ported.
* `Honest.lean`, `Instance.lean`: accepted and rejected runs, and K at 9,600 connections, evaluated.

## (iii) How Verity uses it

`payload` is the `payload` premise of `Verity.Pebbling.coverage`, with the report's ingress roots as
`net`, on the runs with no break. The first missing hypothesis is `Device.Observes` for a real
attester: a deployed row is a bucket's cells, not one tick's bits. Then `coverage`'s `layout`.

The deployed check refines this one (`security/Proofs/Constructions/Network/Refines.lean`,
`refines`). The converse fails by the clauses on the registrations' format that are not carried:
the scan's wiring to the compute audits, its state and start, its ok bits, the class circuit. -/
