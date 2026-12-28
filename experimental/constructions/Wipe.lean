import constructions.Wipe.Instance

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
* THE HEADLINE, `erasure`, COUNT over runs of the graph, one for each (prior content, k reads, table of
  labels), each uniform. A counted accept with the count e publishes f = `threshold` + e bits. For any
  server that holds its declared memory and e bits sent out when the fill ends, and had one of at least
  2^f prior contents: the runs accepted, with no forgery, after which it recovers its prior content are
  a share at most 2^-128. Its hypotheses, by kind:
  - break returned: a forgery (`Forged`) in the run, whose probability nothing here bounds;
  - idealized primitive, the labels' function as a uniform table (`Scheme.ideal`): error the PRF
    advantage a wipe of `Scheme.label`, which nothing bounds and which cannot be dropped;
  - idealized primitive, the reads' derivation from the coins (`Scheme.index`) as uniform reads: its
    error is not stated;
  - trust in the devices: the memory attester's secret, coins and clock, the network attester's count;
  - hardware bound: every tier is declared, every bit sent out is counted, and within the deadline the
    server answers from what it held when the fill ended (`Server`).
  No `Prop` is left to prove. It is of one wipe, and says nothing of an undeclared tier or of later.
* By evaluation (`Honest.lean`, `Instance.lean`): honest runs accepted, counted or not; a wrong, a late,
  an altered, an untrusted and an unmarked one not. An H200 filled whole publishes 39,068,035,213 + e.

The deployed accept (`counted := false`) certifies no bound on what survives: it publishes every declared
bit (`uncounted_certifies_nothing`), since no attester counts the bits out. It certifies the session:
`accepted_attested`. Only the counted wipe publishes a certified bound (`counted_certifies`).

## (iii) How Verity uses it

A later protocol (proof of useful space, forced reads) would start from memory that holds at most f
bits of what was there before. No theorem of Core's reads it yet. First missing hypothesis: a bound on
the bits out; the deployed list measures none.

`Refines.lean`, in the proofs package, ties the deployed check to `accepts` (`refines`, ONE execution, no
assumption), and its published formula to `threshold` (`counted_publishes`). It ties the verifier's check
alone: the deployed rounds are not this graph's. There the verifier derives and sends the session id, the
fill comes in chunks, each answer is tested at the next index, record and signature are one message, and
the count is in the evidence. -/
