import constructions.ForcedReads.Digest
import constructions.ForcedReads.Traffic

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
  2^c ≥ n·q+1 (`Ideal.region_ideal`; the encoding itself: `Ideal.retained`, `called`, `parts`). Held
  share + recomputed share ≥ answered share, a linear tradeoff; `wordwise` is the smaller bound to
  expect. At 2^20 blocks of 2^10-bit words with half the bits retained: under 51.1%
  (`Ideal.realistic`); for short words Core's correction code makes the bound weak.
- The same probability, for a pass that reads every block once: a call's answer is any function of the
  whole memory, and a pass's calls are charged once. So a device that holds `space` bits when the pass
  starts and learns of the memory only by loads and forward calls (a hardware hypothesis) answers all
  but e blocks only if n·log2 q < space + bits loaded + bits of forward answers + c·e + s, off a share
  2^-s (`Ideal.pass_traffic`, `loaded`). It bounds traffic, a share of memory bandwidth.
- Stacking, in this model: a family in which some blocks' encodings are functions of the others' has
  q^m members for m free blocks (`Ideal.determined`), so the bounds credit m blocks. Argued, not a
  theorem: `data_before_keys` is what makes the credited blocks' encodings a whole family, and young
  blocks are the coordinates that may be functions of the others.
- NOT established: anything about a concrete codec. `Region` is the claim over circuits, a `Prop`
  still to be proved; the idealized statements price calls and are silent about computation that
  makes none, and it requires that the seed enter first (`Toy.late_shares_work`). A state halfway
  through an encode that is a chain of calls is a call's answer: per block and as large as the
  encoding. Time is not in the model: a deadline bounds forward calls only through the work
  hypothesis. Open: `Ideal.decoded` idealizes a decode off a block's encoding as telling nothing; for
  a uniform permutation, that the prover with the true decode and the one with this decode differ on
  at most a share calls/q of executions, for every retained function of the permutation.
- With no idealized primitive, in the model of `Credit` (a stronger hardware hypothesis: the chip
  holds at most c blocks' encodings, and a read is computed from one on the chip): reads force at
  least `credit` loads under every policy (`credit_le_loads`). ONE execution of a policy.

## (iii) How Verity would use it

A developer declares the events. With the permutation idealized (`period_ideal`): the bits of memory
not loaded in a pass are at most those the device holds, those of forward answers (a share β·T/E,
`encodes_share`), the young blocks' (a share s·y) and the slack c·e + s. With no idealized primitive
(`period`): of n blocks those not loaded number at most encodes + young + c in Credit's model, where
that a load which is not traffic costs an encode is `Region`, a `Prop` still to be proved. In both,
y = min(1, P/L) for data that lives exactly L (`young_ages`), P ≥ E/g from R1 (`keys_expire_needs_period`), and the
compute share β is a hardware hypothesis; s, y and L are the workload's. The note's formula is the
bound's value (`Numbers.free_bounds`), and its valleys follow (`Numbers.valleys`): under 1.35% at
E = 10 s for 25-minute data, 3.05% at 4.5 s for 5-minute data. Not covered: reads of young blocks, the
honest prover's overhead, a pass's digests (`Ideal.hashed` is about one read), passes across a re-key,
and what the device holds, as a share. No codec exists at 4.5 to 10 s an encode.
The graph takes the events as declared: Core lacks a loop whose length a party decides during the run. -/
