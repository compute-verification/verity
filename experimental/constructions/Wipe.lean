import constructions.Wipe.Satisfiable

/-! # The memory attester's wipe

The memory attester fills a server's memory with n labels, then asks for k of them at random, one at a
time, each due within a deadline on its clock, and signs its record. A server that kept much of what
it held before cannot hold them all. ONE graph of Core's (`graph`): the prover, the verifier and the
memory attester, a trusted device; the network attester too when the wipe is counted
(`Params.counted`). Each turn reads only the wires it names.

## (i) What is fixed before what

1. The parameters and the session id (the graph's input). The attester draws its secret, a wire no
   one else reads (counted: the network attester marks the start), and sends the prover the fill; the
   prover acknowledges. What the prover holds is now fixed: by the secret and the start mark, not the
   coins (`kept_before_coins`, the runs of ONE prover as the devices' inputs vary, no assumption).
2. The attester draws its coins, which name the k reads, and sends the verifier its commitment. Read
   by read it names a label and the prover, which still chooses each answer, answers. After a late
   answer the attester names nothing more; a wrong answer in time is its abort.
3. The attester sends the prover its record and signature, the prover relays both to the verifier
   (counted: the network attester sends its count), the attester sends its openings, and the verifier
   checks (`accepts`).

## (ii) What acceptance establishes

* `accepted_attested`, ONE execution, any prover, any inputs of the devices. Accepted, no read was late
  on the attester's clock and every read was answered with its label (`Attested`), or the prover
  relayed in this run another record than the attester's, with a signature that verifies under a
  trusted key (`Forged`). No hypothesis; the break is returned.
* `joins`, ONE execution, the prover any server (`Server.strategy`): accepted, it is accepted in the
  count on the attester's labels and reads, or it relayed a forgery. No assumption; labels of `bits`
  bits, reads among the labels, below 2^64.
* `reported_count`, ONE execution, any prover: in an accepted counted run the count e the verifier reads
  is the one the network attester's device reported, below 2^64. The graph carries it from that device
  to the verifier; the prover never touches it.
* `complete`, `honest_accepted`, ONE execution, every size: a prover that answers each read with its label
  in time is accepted, its count read, and has relayed no forgery.
* THE HEADLINE, `erasure`, COUNT over runs of the graph, one for each (prior content, secret, coins), each
  uniform on its list. A run's accept publishes f = `threshold` + e bits, e that run's own count. For any
  server: the runs accepted, with no forgery, whose f is at most the bits of the prior content, and after
  which the server recovers that content (`Kept`), are a share at most 2^-128 + ε_labels + ε_reads.
  Its hypotheses, by kind:
  - break returned: a forgery (`Forged`) in the run, whose probability nothing here bounds;
  - idealized primitive, the labels' function as a uniform table: error ε_labels (`labelsAdvantage`), the
    advantage of ONE test in telling the N labels of a secret from a uniform table. The test runs the
    server on a prior content and coins of its own, and passes when the wipe fails (`Survives`);
  - idealized primitive, the reads' derivation from the coins as uniform reads: error ε_reads
    (`readsAdvantage`), the same test's advantage in telling the k reads of coins from uniform ones, on a
    uniform table; at most their statistical distance;
  - trust in the devices: the memory attester's secret, coins and clock; the network attester's count, in
    each run at least the bits sent out when the fill ended (`count`);
  - hardware bound (`Fits`): the states with e bits sent out are at most 2^(declared memory + e), and
    within the deadline the server answers from its state when the fill ended (`Server`);
  - form: labels of `bits` bits and reads among the labels, below 2^64 (`Shaped`).
  It is of one wipe, and says nothing of an undeclared tier or of later.
* What a deployment must supply: both errors. Drawn, a table for a secret and k reads for coins, both are 0
  (`drawn_errors`). Derived from short keys, neither is known here: a pseudorandom function's assumption
  bounds each only for a server cheap enough to run inside the test, and the statistical distance is
  then near 1, so it bounds nothing. A server here is any functions, of any cost.
* `h200_erasure`, COUNT: an H200 filled whole publishes 39,068,035,213 + e. The headline's hypotheses hold
  together with an accepted run, both errors 0, at that size for every e below 2^64 (`h200_satisfiable`), and
  at ratio 2 on 640 bits (`satisfiable`).
* By evaluation (`Honest.lean`): honest runs accepted, counted or not; a wrong, a late, an altered, an
  untrusted and an unmarked one not.

The deployed accept (`counted := false`) certifies no bound on what survives: it publishes every declared
bit (`uncounted_certifies_nothing`), since no attester counts the bits out. It certifies the session:
`accepted_attested`. Only the counted wipe publishes a certified bound (`counted_certifies`).

## (iii) How Verity uses it

A later protocol (proof of useful space, forced reads) would start from memory that holds at most f
bits of what was there before. No theorem of Core's reads it yet. First missing hypothesis: a bound on
the bits out; the deployed list measures none. Where the count reaches the verifier through the prover
instead, its own signature must be checked, and a forgery of it returned: this graph has neither.

`Refines.lean`, in the proofs package, ties the deployed check to `accepts` (`refines`, ONE execution, no
assumption), and its published formula to `threshold` (`counted_publishes`). It ties the verifier's check
alone: the deployed rounds are not this graph's. There the verifier derives and sends the session id, the
fill comes in chunks, each answer is tested at the next index, record and signature are one message, and
the count is in the evidence. -/
