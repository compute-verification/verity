import constructions.ForcedReads.Digest

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed
(Expiry). The sequence of events is declared; the block a read names is the prover's choice.

## (i) What is fixed before what

- The first m messages of a run are a function of the verifier's coins among them (`fixed_before`,
  from the run of the graph). So: a block's commitment is fixed before its key and before the coins of
  every later event (`commitment_before_later_coins`); a read's index, and with it the block's
  commitment and key in use, before the read's seed; the digest only after it.
- Under both resealing rules, at every moment every credited block's data was committed before every
  key in use was drawn (`data_before_keys`), and in the run of any strategy its commitment is fixed
  before that key's coin (`credited_commitment_before_key`). Without either rule a sequence violates
  it (`without_keys_expire`, `without_new_data_waits`), and the stacking run is accepted (`Toy.stacker`).
- After a block's key the prover can still choose: which blocks to read and when, the data of every
  later write (which can be an encoding it has seen: stacking), and what it retains. After a read's
  seed it can still compute anything; nothing here limits that computation.

## (ii) What acceptance establishes

- ONE execution, no assumption: the messages pass the check (`accepted`), so every read the sample
  coin opens has data B and a salt with commitment = commit B salt and
  digest = H(seed, Encode(key, B)), the key being the block's when the index was sent (`accepts_holds`).
- ONE execution, an explicit break otherwise: two openings of a read hold the same data, or are a
  collision of the commitment (`same_data_or_collision`).
- Probability over the sample coin: a read not opened is not checked. The rate is the sample's; in a
  deployment every read's relation is proved (SPOT over an argument), which is not this library.
- Probability over a read's seed, error c / #seeds, c a property of H (an idealized random function H
  with d-bit digests gives about #seeds / 2^d): a digest fixed before the seed (`digest_before_seed`).
- Probability over a key, error 1 / #keys, for a codec that separates keys (a `Prop` of the codec,
  proved for the toy): data fixed before a key is that key's encoding of a fixed block
  (`carries_at_most_once`). With (i): no credited block carries another block's encoding.
- Probability over the encodings, the read's address and H at the read's encoding, with two idealized
  primitives: Encode(σ, ·) a uniformly random permutation for each key (so the n encodings are uniform
  over all sequences of n words) and H a random function to D digests at a fresh seed. A prover that
  retains `space` bits, any function of the encodings, and after the address makes t calls, at most T
  about the memory with r answers each (a forward call on a part, a decode), r^T·t ≤ 2^a, answers a
  share of reads at most 1 − (e+1)/n·(1 − 2^-s) + 1/D whenever space + a·n + c·e + s ≤ n·log2 q,
  2^c ≥ n·q+1 (`Ideal.region_ideal`; answering the encoding itself: `Ideal.retained`, `called`,
  `decoded`, `parts`). Retained bits and the bits answered after the seed must reach the encodings'
  bits: held share + recomputed share ≥ answered share, a linear tradeoff; `wordwise` is the smaller
  bound to expect. At 2^20 blocks of 2^10-bit words with half the bits retained the share is under
  51.1% (`Ideal.realistic`); for short words Core's correction code makes the bound weak. A pass that
  shares its calls among its reads: `Ideal.pass_share`.
- NOT established: anything about a concrete codec. `Region` is the claim over circuits, a `Prop`
  still to be proved; the idealized statement prices calls and is silent about computation that makes
  none. It requires that the seed enter first (`Toy.late_shares_work`). A state halfway through an
  encode is, for an encode that is a chain of calls, a call's answer: per block and as large as the
  encoding, so holding it is holding the encoding. A decode off a block's encoding is idealized as
  telling nothing (`Ideal.decoded`). The bound is on space for data chosen before the keys: for
  credited blocks that is what (i) gives; for young blocks it fails (stacking), the second term of
  the cost model.
- In the model of `Credit` (a hardware hypothesis: the chip holds at most c blocks' encodings, and a
  read is computed from an encoding on the chip): a sequence of reads forces at least `credit` loads
  under every policy and every cut into windows (`credit_le_loads`). ONE execution of a policy. It
  bounds traffic (a share of memory bandwidth), not space.

## (iii) How Verity would use it

A developer declares the events and the chip's capacity c. The period statement (`period`): of n blocks
of memory, read once a pass, those not forced through memory traffic number at most encodes + young + c,
with encodes/n ≤ β·T/E (`encodes_share`) and young/n ≤ s·y; y = min(1, P/L) for data that lives exactly
L (`young_ages`), and P ≥ E/g from R1 (`keys_expire_needs_period`). ONE execution of a policy.
Hypotheses by kind: Credit's model and the cheater's compute share β are hardware hypotheses; that a
load which is not traffic costs an encode is `Ideal.pass_share` with the permutation idealized, a pass
at a time, and `Region`, a `Prop` still to be proved, for a concrete codec; s, y and L are the
workload's. The note's formula is this bound's value (`Numbers.free_bounds`), and its valleys follow
(`Numbers.valleys`): under 1.35% at E = 10 s for 25-minute data, 3.05% at 4.5 s for 5-minute data. Not
covered: reads of young blocks, the honest prover's overhead, and c/n. No codec exists at 4.5 to 10 s an
encode.
The graph takes the events as declared: Core lacks a loop whose length a party decides during the run. -/
