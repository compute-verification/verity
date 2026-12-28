import constructions.Network.Protocol
import constructions.Network.Honest
import constructions.Network.Sound
import constructions.Network.Headline
import constructions.Network.Count
import constructions.Network.Instance
import constructions.Network.Open

/-! # Network accounting, by attested records

The network attester signs, for each window of a period, a certificate of each of its link's three
records and the head of the rows it committed in each direction. The prover declares a registration
that names those rows' roots. The verifier holds each signed head to its registration. The graph
(`Protocol.lean`: `graph`) has the report first: Core's `Rounds.network` has the declaration first,
which cannot name roots the attester has yet to sign.

## (i) What the prover has to solve

Fixed before each challenge:
* Before any message: `Params`, the attester's keys, each with its session and first window, the
  period's windows, the schedule's digest, the units of a window's audit.
* Before the declaration: the report, which the attester sends having read no message.
* Before the audits' coins: the report and the declaration. The check does not read these coins.

Still the prover's choice:
* After the report: which roots each registration names, and the compute audits it registers.
* After the coins: every answer.

## (ii) What acceptance establishes

* `accepted_strategy`. ONE execution, any prover, playing any party but the verifier. No assumption.
  The run is the five deliveries in order, and `accepts` holds of its report, declaration and answers.
* `attested`. ONE execution, any prover. Break returned: `Break` (a signature on a digest the attester
  did not sign, a record's digest that is a rows head, or two heads with one digest). For each window,
  for ingress and for egress, the attester signed rows whose commitment the window's registration
  names, under the entry's key and session and the window's domain. Error 0.
* `ingress`. ONE execution, any prover. Break returned: `Break`. The rows behind a window's ingress
  root are the bits that entered the devices behind the link, tick by tick. Error 0.
  - Trust in a device: the network attester signs the rows it saw (`Device.Honest`).
  - Hardware bound: row j is the link's bits at that row's tick (`Device.Observes`); the link is the
    only route into the devices (Core's `Mediated`), within the rates (Core's `Fits`).
* `payload`, the headline. ONE pair of executions, under the hypotheses of `ingress`. Break returned:
  `Break`, or two sequences of rows with one commitment. Two accepted periods whose reports hold the
  same ingress roots received the same bits at every tick. Error 0.
* `leak`, `secrets`. COUNT. Counted over: any family of executions with one covert sender. The secret
  takes at most 2^K values, K the count the period publishes. `Prop`s still to be proved: `Explained`
  (what K counts fixes the secret) and `Counted` (each view stays within its term's count).

Not established:
* What a certificate's digest stands for. The check opens no record: no count of cells, no status, no
  traffic compared with a declared value.
* That an answer is its audit's verdict (`Audited`, a `Prop` still to be proved), or a window's error
  (`WindowError`, the same).
* The bits that left the devices: egress has `attested` alone.
* A bound on jitter, or when the traffic happened.

## (iii) How Verity uses it

`payload` is the hypothesis `payload` of Core's `Verity.Pebbling.coverage`, with the report's ingress
roots as `net`, on the runs with no break. First missing hypothesis: `Device.Observes` for a real
attester, whose row is a bucket's cells and not one tick's bits. Then `coverage`'s `layout`.

The deployed check (`security/Proofs/Constructions/Network/Refines.lean`), one period in the rows form:
* `refines`. ONE execution, no assumption: where it accepts, `accepts` accepts the decoded messages.
  The converse is false: the deployed check also tests the scan's wiring to the compute audits, its
  state and start, its ok bits and the class circuit.
* It accepts at most one window a period (`scanStartChecks`).
* Not carried over: the records check, the rows audit and the span check, which the period does not run.

Parameter point (`Instance.lean`, by evaluation): 9,600 connections of at most 4,096 cells. K is
249,600 bits before any window's term.

Do not conclude: that K bounds what a real period leaks, since `Explained` and `Counted` are open, or
that the declared traffic is the traffic: nothing compares them. -/
