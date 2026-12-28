import constructions.Network.Protocol
import constructions.Network.Honest
import constructions.Network.Sound
import constructions.Network.Headline
import constructions.Network.Count
import constructions.Network.Instance
import constructions.Network.Open

/-! # Network accounting, by attested records

The construction is the check of one period: the one check of network accounting that a deployed
configuration runs (`NetworkVerifier.Period.protocol.check`, the `communication` entry of onsite's
list). The attester's signed rows are what it reads. Not carried over: the records check, which no
configuration runs and nothing else reads; the rows audit, which only the relay launches; the span
check, which a development composite reads for the wipe's count and the period does not.

## (i) What is fixed before what

1. Before any message, `Params`: the attester's keys, each with its session and the window it starts
   at, the period's windows, the schedule's digest, the units of a window's audit.
2. The report, by the attester, having read no message: for each window a certificate of each of
   the link's three records, and for ingress and for egress the signed head of the rows' root.
3. The declaration, by the prover, having read the report: a registration for each window, which
   names the report's roots under the window's domains, and one for each compute audit.
4. The audits' coins, after the declaration. The check does not read them.
5. The answers, by the prover, and the verdict on the report, the declaration and the answers.

`graph` (`Protocol.lean`) is these five turns, from Core's actions; Core lacks no primitive. Core's
`Rounds.network` puts the declaration before the report: a change of order, named here, since a
registration names roots the attester signed. After the report the prover still chooses which roots
each registration names, and every answer.

## (ii) What acceptance establishes

What limits any claim today, about the deployed verifiers:

* Only the period check is run by a configuration. A relay run is covered by the rows audit only
  where its result says the Lean check accepted: the relay accepts with it absent or not covered.
* The period check opens no record: a certificate's digest is compared with nothing, so the three
  certificates establish that the key signed some digest for that end and window, no count of cells
  and no status. It compares no traffic with a declared value.
* It does not verify the answers it reads (`Open.lean`, `Audited`), its verdict does not read the
  jitter bound, and it accepts a period of at most one window.
* Nothing in a run marks when the traffic happened.

Each line is about ONE execution unless marked COUNT. A break is exhibited: `Break` (a signature
that verifies under a listed key on a digest the attester did not sign; a record's digest it signed
that is a rows head; two heads with one digest), or two sequences of rows with one commitment.

* `accepted_strategy`. For any prover, playing any party but the verifier: an accepted run is the
  five deliveries in the order of (i), and `accepts` holds of its three messages. No assumption.
* `attested`. For each window: it picks a listed entry, and for ingress and for egress the attester
  signed, under that entry's key and session and that window's number, rows whose commitment the
  window's registration names under that window's domain; or a `Break`. Error 0. No trust taken:
  `Device.issued` is whatever the device signed.
* `ingress`, `payload` (the headline). Trust in the attester's device: `Device.Honest`, the rows it
  signs are the rows it saw. Hardware: `Device.Observes`, row j of a window is the bits the link
  delivered at that row's tick; Core's `Mediated` and `Fits`, the link is the only route into the
  devices behind it. Then the window's ingress root commits the bits that entered those devices,
  tick by tick, and two accepted periods with the same ingress roots received the same bits; or a
  break. Error 0. Egress has `attested` alone: no hardware statement of Core's is about it.
* `leak`, `secrets` (`Count.lean`, `Open.lean`). COUNT over a family of executions: if the secret
  of a covert sender is fixed by the schedule of cells, the lengths, the starting state and each
  window's observation (`Explained`, a `Prop` still to be proved), and each takes at most its
  term's count of values (`Counted`, still to be proved), the secret takes at most 2^K values. The
  error of a window's term (`WindowError`) is the sampled audit's count, not imported here.
* `Honest.lean`, `Instance.lean`: accepted and rejected runs of the graph and of a period of two
  windows under two sessions, and K at 9,600 connections of 4,096 cells, by evaluation.

## (iii) How Verity uses it

`payload` is the `payload` premise of `Verity.Pebbling.coverage` with the report's ingress roots as
the network record `net`, at the ticks the windows cover, on the runs with no break. The first
missing hypothesis is `Device.Observes` for a real attester: that a row is the link's bits at one
tick, padding included, where the deployed rows are cells of a bucket. After it, `coverage`'s
`layout`: that the roots also fix which gate each delivered bit is.

The deployed check refines this one (`security/Proofs/Constructions/Network/Refines.lean`): where
it accepts, `accepts` holds of the decoded messages under the deployed primitives. The converse
fails by the clauses on the registrations' format that the library does not carry: the scan's
wiring to the compute audits, its state and start, its ok bits and the class circuit. -/
