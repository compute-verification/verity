module

public import constructions.Network.Protocol
public import constructions.Network.Honest
public import constructions.Network.Sound
public import constructions.Network.Headline
public import constructions.Network.Count
public import constructions.Network.Instance
public import constructions.Network.Open

/-! # Network accounting, by attested records

The construction is the check of one period, the one network check a deployed configuration runs
(`NetworkVerifier.Period.protocol.check`, onsite's `communication`). Not carried over: the records
check (no configuration runs it, nothing reads it), the rows audit (only the relay launches it), the
span check (a development composite reads it for the wipe's count; the period does not).

In Core's design. Computation: none: this is a check on an attester's report. Construction: none: `attest` is
the attester's report, and there is no y and no T of the prover's. Response: a digest of the link's rows,
the root the attester signs, with no opening the check verifies. Handoff: not applicable: `payloads` supplies
the `payload` premise of Core's `Verity.Pebbling.coverage`. Program form: plain Lean functions called from
the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
* Before any message: `Params`, a Lean parameter no message carries: the attester's keys, each with its
  session and first window, the period's windows, the schedule's digest, the units of a window's audit.
  The declaration is neither this nor the graph's input: it is the prover's first message.
* Before the declaration: the report, which the attester sends having read no message: for each window
  a certificate of each of the link's three records, and the signed heads of the ingress and egress rows.
* Before the audits' coins: the report and the declaration. The check does not read these coins.

Still the prover's choice:
* After the report: which roots each registration names, and the compute audits it registers.
* After the coins: every answer.

## (ii) What acceptance establishes

What limits any claim today (`NetworkVerifier/Period.lean`):

* It opens no record (`rowsExecutionPhaseCheck`, `certifiesOn`): a certificate's digest is compared
  with nothing, so the three certificates show only that the key signed some digest for that end
  and window. No count of cells, no status, no traffic compared with a declared value.
* It verifies no answer it reads (`answered`; `Open.lean`, `Audited`).
* Its verdict does not read the jitter bound (`check`; the bound enters `Scan.terms` alone).
* It accepts at most one window a period (`scanStartChecks`).
* Only this check is run by a configuration. A relay run is covered by the rows audit only where
  its result says the Lean check accepted.
* Its only time is the attester's: each session signs its start, in milliseconds of its key's life on the attester's
  clock (`NetworkVerifier.Period.startCheck`), a clause not carried here. Nothing in a run ties that life to a time outside it.

Each line is ONE execution unless marked. A break is data of the run, returned by a finder:
* `Attester.findBreak`, on the report's own rows and what the attester signed (`findBreak_mem`): a `Forgery`, a rows
  head it signed as a record's digest (`crossed`), or a `HashCollision` of the rows head.
* `HashCollision.between`, on rows opened and rows seen (`between_mem`): a `HashCollision` of the rows' commitment.
* `accepted`. Any prover, playing any party but the verifier: an accepted run is the five
  deliveries in the order of (i), and `accepts` holds of its three messages. No assumption.
* `accepts_holds`. For each window and for ingress and egress: the attester signed, under the picked
  entry's key and session and the window's number, rows whose commitment is the root the report signs and
  the registration names for that window; or `Attester.findBreak` returns a break. Error 0; no trust taken.
* `headline`, any prover. One accepted period, each window: any rows that open the ingress
  root the report signs are, tick by tick, the bits that entered the devices behind the link; or
  `HashCollision.between` returns them beside the rows the device saw; or `Attester.findBreak` returns a break of the
  report's ingress rows. Error 0. Its hypotheses, by kind:
  - breaks returned: by `Attester.findBreak`, the attester's signature and the rows head; by `HashCollision.between`, the
    rows' commitment. Neither finder's success is bounded (Not established);
  - trust in the attester's device (`Attester.Honest`: the rows it signs are the rows it saw);
  - hardware: `Attester.Observes` (row j is the link's bits at that row's tick), Core's `Mediated`, `Fits`.
  `ingress`, under the same: that root commits the rows the device saw. Egress has `accepts_holds` alone.
* `payloads`, a PAIR of executions: with one ingress root in a window, both received the same bits there;
  or `Attester.findBreak` returns a break of either, or `HashCollision.between` the two devices' rows. With two roots
  nothing follows.
* `Satisfiable.lean`, at two-bit digests: the hypotheses hold with no break (`satisfiable`, `distinct`); the
  conclusion fails of a refused report (`refused`); each cheat's break is its own (`cheats`, `opened`).
* `leak`, `secrets`. COUNT: if a covert sender's secret is fixed by the schedule of cells, the
  lengths, the starting state and each window's observation (`Explained`), each within its term's
  count (`Counted`), the secret takes at most 2^K values. Both are a `Prop` still to be proved, as is a
  window's error, a count over the audit's coins (`WindowError`).
  `secrets_satisfiable`: the hypotheses of `secrets` hold together.
* `Honest.lean`, `Instance.lean`: honest, rejected and forged runs, and K at 9,600 connections, evaluated.

Not established: how often a finder succeeds, so `headline` has no COUNT. The only coins of `graph` are the
audits', which come after the report and which `Attester.findBreak` does not read. A bound κ for
`Common.Finder.charge` needs a set of runs over which the attester's key and the hash vary; `Scheme` fixes both.

## (iii) How Verity uses it

`headline` is for an audit whose extractor gives the rows its registration's root opens to: they are the
link's bits, or the run gives a break. No theorem reads it yet. `payloads` gives the `payload` premise, the
ingress roots as `net`, only on a family with no break and no two executions in collision: at most one
payload a sequence of roots. The first missing hypothesis is `Attester.Observes` for a real attester: a
deployed row is a bucket's cells, not one tick's bits.

Where the period is in the rows form, the deployed check refines this one
(`security/Proofs/Constructions/Network/Refines.lean`, `refines`), and the K it publishes is this one's
(`published_K`). The rows' commitment is there any function, a parameter: the deployed check computes none, so whose
collision `HashCollision.between` returns is the caller's to say. The converse fails by the clauses on the
registrations' format that are not carried: the scan's wiring to the compute audits, its state and
start, its ok bits, the class circuit. -/

@[expose] public section
