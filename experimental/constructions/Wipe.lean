import constructions.Wipe.Instance

/-! # The memory attester's wipe

The memory attester fills a server's memory with n labels, then asks for k of them at random, one at a
time, each due within a deadline on its clock, and signs its record. A server that kept much of what
it held before cannot hold them all. ONE graph of Core's (`graph`): the prover, the verifier and the
memory attester, a trusted device; the network attester too when the wipe is counted
(`Params.counted`). Each turn reads only the wires it names. Core lacks no primitive for the messages;
its `Strategy` cannot say what a prover keeps: it answers from all it was delivered, the fill included.

## (i) What is fixed before what

1. The parameters and the session id (the graph's input). The attester draws its secret, a wire no
   one else reads (counted: the network attester marks the start), and sends the prover the fill; the
   prover acknowledges.
2. Then the attester draws its coins, which name the k reads, and sends the verifier its commitment.
   Read by read it names a label and the prover answers. After a late answer it names nothing more; a
   wrong answer in time is its abort.
3. The attester sends the prover its record and signature, the prover relays both to the verifier
   (counted: the network attester sends its count), the attester sends its openings, and the verifier
   checks (`accepts`).

`kept_before_coins`, the runs of ONE prover as the devices' inputs vary, no assumption: the log through
the acknowledgement is fixed by the secret and the start mark, and does not vary with the coins.

## (ii) What acceptance establishes

The headline, `Erasure`, is a `Prop` NOT yet proved in this library; the old package proves it for the
deployed form (`Verity.Constructions.Wipe.erasure`, on `PousStreamedWipe.win_count`). The deployed
accept (`counted := false`) certifies nothing (`uncounted_certifies_nothing`): it publishes every
declared bit as what may survive, since no attester counts the bits out; it establishes the session
below. The counted wipe adds the network attester's count e, and publishes `threshold` + e bits,
certified (`counted_certifies`).

* `accepted_attested`, ONE execution of the graph, any prover, any private inputs of the devices. If
  the run is accepted, the attester made a record from its secret, its coins and the prover's answers,
  and either no read was late on its clock and every read was answered with its label (`Attested`), or
  the prover relayed, in this run, another record with a signature that verifies under a trusted key
  (`Forged`).
  No hypothesis; the break is returned. The attester's turns follow the graph: trust in the device.
* `joins`, ONE execution of the graph, any server as its prover (`Server.strategy`): accepted, it is
  accepted in the count on the attester's labels and reads, or it relayed a forgery (`Forged`). No
  assumption; labels of `bits` bits, reads among the labels, below 2^64.
* `compression`, COUNT over the worlds (prior content z, table of labels L), no assumption: for fixed
  reads, history and set T of labels, the worlds in which the server recovers z and answers all of T
  are at most (states it can hold when the fill ends)·(tables off T).
* THE HEADLINE, `Erasure`, COUNT over the executions (z, the k reads, L), each uniform: a `Prop` still
  to be proved here, proved with Mathlib (`PousStreamedWipe.win_count`, and the old `erasure`): the
  executions in which a server holding M bits when the fill ends, with E bits sent out, answers every
  read and recovers its q bits of prior content are a share at most 2^-128 once q ≥ `threshold` + E
  and the ratio `samples`. By kind:
  - idealized primitive, the labels' function as a uniform table: error the PRF advantage a wipe of
    `Scheme.label`, which nothing bounds and which cannot be dropped (old `erasure_needs_prf`);
  - idealized primitive, the derivation of the reads from the coins (`Scheme.index`) as uniform reads:
    no error term stated;
  - trust in the memory attester (its secret, coins and clock) and, counted, in the network attester;
  - `Prop`s still to be proved, about the hardware: every tier is in M, every bit out in E (counted:
    the counted link is the only way out).
  The headline is about one wipe, and says nothing of a tier not declared or of what follows.
* By evaluation (`Honest.lean`, `Instance.lean`): honest runs accepted, counted or not; a wrong, a late,
  an altered, an untrusted and an unmarked one not; an H200 filled whole publishes 39,068,035,213 + e.

## (iii) How Verity uses it

A later protocol (proof of useful space, forced reads) would start from memory that holds at most
`threshold` + e bits of what was there before. No theorem of Core's reads it yet. First missing
hypothesis: a bound on the bits out; the deployed list measures none.

Where the mathematical protocol differs from the deployed one: the session id is the graph's input
(deployed: the verifier derives and sends it); the fill is one message (deployed: chunks); the record
holds the times and the mark, and the record turn tests every answer (deployed: a batch holds a wrong
count and a digest, and each answer is tested at the next index); record and signature are relayed as
two messages (deployed: one); the count reaches the verifier on the network attester's wire (deployed:
in the evidence, tied to its span by the composite); the ratio is declared and tested (deployed: the
largest is computed). `Refines.lean`, in the proofs package, ties the deployed check to `checks`. -/
