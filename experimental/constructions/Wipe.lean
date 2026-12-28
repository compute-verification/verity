import constructions.Wipe.Instance

/-! # The memory attester's wipe

The memory attester fills a server's memory with n labels, then asks for k of them at random, one at a
time, each due within a deadline on its clock, and signs its record. A server that kept much of what
it held before cannot hold them all. The graph (`graph`) has the prover, the verifier and the memory
attester, and the network attester too when the wipe is counted (`Params.counted`). Each turn reads
only the wires it names. The primitives are the fields of `Scheme`; no law is assumed of any.

## (i) What the prover has to solve

Fixed before each challenge:
* Before the coins that name the reads: the parameters, the session id, and everything the prover
  holds when the fill ends. That is fixed by the attester's secret and the start mark, not by the
  coins (`kept_before_coins`: ONE prover as the devices' inputs vary, no assumption).
* Before read j: the replies to the earlier reads.

Still the prover's choice:
* During the fill: what it keeps of its prior content and of the labels, and what it sends out.
* After each read: its reply. A late reply ends the reads; a wrong one in time is the attester's abort.
* After the record: which record and signature it relays to the verifier.

## (ii) What acceptance establishes

* `accepted_attested`. ONE execution, any prover, any inputs of the devices. Break returned: a forgery.
  No read was late on the attester's clock and every read was answered with its label (`Attested`), or
  the prover relayed another record than the attester's with a signature that verifies under a trusted
  key (`Forged`).
* `joins`. ONE execution, the prover any server (`Server.strategy`), labels of `bits` bits and reads
  among the labels, below 2^64. Break returned: a forgery. An accepted run is one the count counts.
* `erasure`, the headline. COUNT, any server (`Server`), at most 2^64 labels. Counted over: the prior
  contents (a family of at least 2^f), the k reads and the table of labels, each uniform. An accept
  with the count e publishes f = `threshold` + e bits. The runs accepted, with no forgery, after which
  the server recovers its prior content are at most a share 2^-128.
  - Primitive idealized: the labels' function, as a uniform table (`Scheme.ideal`). Error: the PRF
    advantage against `Scheme.label`, once a wipe, which nothing here bounds.
  - Primitive idealized: the reads' derivation from the coins (`Scheme.index`), as uniform reads.
    Its error is not stated.
  - Break returned: the forgery, whose probability nothing here bounds.
  - Trust in a device: the memory attester's secret, coins and clock; the network attester's count.
  - Hardware bound: every tier of memory is declared, every bit sent out is counted, and within the
    deadline the server answers from what it held when the fill ended.
* `uncounted_certifies_nothing`, `counted_certifies`. No assumption: an accept that is not counted
  publishes every declared bit as what may survive, certified false; a counted one whose ratio
  samples publishes the certified bound f.

Not established:
* Anything about an undeclared tier, or about memory after the wipe.

## (iii) How Verity uses it

A later protocol (proof of useful space, forced reads) would start from memory that holds at most f
bits of what was there before. No theorem of Core reads it yet. First missing hypothesis: a bound on
the bits sent out, which the deployed list does not measure.

The deployed check (`security/Proofs/Constructions/Wipe/Refines.lean`):
* `refines`. ONE execution, no assumption: where it accepts, `accepts` accepts the run's messages.
  The converse is false. `counted_publishes`: the deployed formula is `threshold`.
* Missing: a theorem that makes a deployed prover a prover of `graph`. In the deployed rounds the
  verifier sends the session id, the fill comes in chunks, each answer is tested at the next index,
  record and signature are one message, and the count is in the evidence.

Parameter points (`Instance.lean`, by evaluation):
* An H200 filled whole, counted: 2,365,587,456 labels of 512 bits, 2,906 reads. An accept publishes
  39,068,035,213 + e bits.
* The deployed list, not counted: 4 labels of 512 bits, 3 reads. An accept publishes all 2,048 bits.

Do not conclude: that a deployed accept bounds what survives. It is not counted, so it certifies the
session alone (`accepted_attested`). -/
