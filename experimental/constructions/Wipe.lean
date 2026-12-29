import constructions.Wipe.Satisfiable

/-! # The memory attester's wipe

The memory attester fills a server's memory with n labels, then asks for k of them at random, one at a
time, each due within a deadline on its clock, and signs its record. A server that kept much of what
it held before cannot hold them all. ONE graph of Core's (`graph`): the prover, the verifier and the
memory attester, a trusted device; the network attester too when the wipe is counted
(`Params.counted`). Each turn reads only the wires it names.

In Core's design. Computation: none: this is a test that memory was erased. Construction: none: the prover
(`honest`) keeps the fill and answers from it, and there is no y; the nearest to additional values T are the
labels (`Scheme.table`). Response: the labels read, themselves, to the memory attester; the verifier reads
its signed record. Handoff: not applicable: `headline` supplies a bound on the prior content that survives,
which no theorem of Core's reads yet. Program form: plain Lean functions called from the graph's rounds;
none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
* Before any message: the session id, the graph's input; the parameters (`Params`) and the primitives
  (`Scheme`), Lean parameters no message carries.
* Before the coins that name the reads: everything the prover holds when the fill ends. That is fixed by the
  attester's secret and the start mark, not by the coins (`kept_fixed`: the runs of ONE prover as the
  devices' inputs vary, no assumption).
* Before read j: the replies to the earlier reads, by the graph's order; no theorem here states it.

Still the prover's choice:
* During the fill: what it keeps of its prior content and of the labels, and what it sends out.
* After each read: its reply. A late reply ends the reads; a wrong one in time is the attester's abort.
* After the record: which record and signature it relays to the verifier.

## (ii) What acceptance establishes

* `attested`, ONE execution, any prover, any inputs of the devices. Accepted, no read was late
  on the attester's clock and every read was answered with its label (`Attested`), or the finder
  `forgery` returns the record and signature the prover relayed in this run, which verify under a trusted
  key and which the attester did not sign (`forgery_mem`). No assumption; break returned: this forgery.
  The clock is an input of the attester's, the same whole sequence of times at every turn: that each
  time was read when its message passed is trust in its device, not enforced by the graph.
* `joins`, ONE execution, the prover any server (`Device.strategy`): accepted, it is accepted in the
  count on the attester's labels and reads, or `forgery` returns this run's forgery. No assumption; form:
  labels of `bits` bits, reads among the labels, below 2^64.
* `reported_count`, ONE execution, any prover: in an accepted counted run the count e the verifier reads
  is the one the network attester's device reported, below 2^64. The graph carries it from that device
  to the verifier; the prover never touches it.
* `complete`, `honest_accepted`, ONE execution, every size: a prover that answers each read with its label
  in time is accepted, its count read, and `forgery` returns none.
* `headline`, COUNT over runs of the graph, one for each (prior content, secret, coins), each
  uniform on its list. A run's accept publishes f = `threshold` + e bits, e that run's own count. For any
  server: the runs accepted whose f is at most the bits of the prior content, and after which the server
  recovers that content (`Kept`), are at most the share 2^-128 + (ε_labels + ε_reads)/den of the runs, and κ.
  It is `headline_unbroken`, the same count with no κ over the runs that hold no forgery, and `Finder.charge`.
  Its hypotheses, by kind:
  - break returned; bounded by the finder's success κ: `forgeries`, which is `forgery` on each of these
    runs, returns a forgery on at most κ of them. What bounds κ is the signature's unforgeability, not here;
  - idealized primitive, the labels' function as a uniform table: error ε_labels/den (`LabelsWithin`), the
    advantage of ONE test in telling the N labels of a secret from a uniform table. The test runs the
    server on a prior content and coins of its own, and passes when the wipe fails (`Survives`);
  - idealized primitive, the reads' derivation from the coins as uniform reads: error ε_reads/den
    (`ReadsWithin`), the same test's advantage in telling the k reads of coins from uniform ones, on a
    uniform table; at most their statistical distance;
  - trust in the devices: the memory attester's secret, coins and clock; the network attester's count, in
    each run at least the bits sent out when the fill ended (`count`);
  - hardware bound (`Fits`): the states with e bits sent out are at most 2^(declared memory + e), and
    within the deadline the server answers from its state when the fill ended (`Device`);
  - form: labels of `bits` bits and reads among the labels, below 2^64 (`Shaped`).
  It is of one wipe, and says nothing of an undeclared tier or of later.
* What a deployment must supply: both errors. Drawn, a table for a secret and k reads for coins, both are 0
  (`drawn_errors`). Derived from short keys, neither is known here: a pseudorandom function's assumption
  bounds each only for a server cheap enough to run inside the test, and the statistical distance is
  then near 1, so it bounds nothing. A server here is any functions, of any cost.
* `h200_point`, COUNT: an H200 filled whole publishes 39,068,035,213 + e. The headline's hypotheses hold
  together with an accepted run, both errors and κ 0, at that size for every e below 2^64 (`h200_satisfiable`), and
  at ratio 2 on 640 bits (`satisfiable`).
* By evaluation (`Honest.lean`): honest runs accepted, counted or not; a wrong, a late, an altered, an
  untrusted and an unmarked one not; the finder on an honest and on a forging run (`Instance.lean`).

The deployed accept (`counted := false`) certifies no bound on what survives: it publishes every declared
bit (`uncounted_certifies_nothing`), since no attester counts the bits out. It certifies the session:
`attested`. Only the counted wipe publishes a certified bound (`counted_certifies`).

## (iii) How Verity uses it

A later protocol (proof of useful space, forced reads) would start from memory that holds at most f
bits of what was there before. First missing hypothesis: a bound on
the bits out; the deployed list measures none. Where the count reaches the verifier through the prover
instead, its own signature must be checked, and a forgery of it returned: this graph has neither.

`Refines.lean`, in the proofs package, ties the deployed check to `accepts` (`refines`, ONE execution, no
assumption), and its published formula to `threshold` (`counted_publishes`). It ties the verifier's check
alone: the deployed rounds are not this graph's. There the verifier derives and sends the session id, the
fill comes in chunks, each answer is tested at the next index, record and signature are one message, and
the count is in the evidence. -/
