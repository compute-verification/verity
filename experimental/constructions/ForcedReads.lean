import constructions.ForcedReads.Numbers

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
  key in use was drawn (`data_before_keys`); without either rule a sequence violates it
  (`without_keys_expire`, `without_new_data_waits`), and the stacking run is accepted (`Toy.stacker`).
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
- NOT established: that the prover held anything. Encode(σ, B) is a function of values the prover
  knows, so no bound on retained bits is information-theoretic. The claim is `Region`: for every
  `space` bits retained as a function of the keys and every circuit of at most `work` gates run after
  the seed, the answered share of reads of a uniform block is at most `bound space work`. A `Prop`
  still to be proved; for a concrete codec and H it is a lower bound on circuits for an explicit
  function. It requires that the seed enter first: `Toy.late_shares_work` is a codec without that and
  the prover that does one encode for all blocks. A state halfway through a seed-first encode is per
  block and as large as the encoding, so holding it is dominated by holding the encoding. For a codec
  that encodes word by word the bound to expect is `wordwise`: held share over one minus recomputed
  share. `space_or_work` and `held_or_recomputed` consume the claim. `Region` bounds space (a share
  of memory) for data chosen before the keys. For credited blocks that is what (i) gives; for young
  blocks it fails (stacking), and they are the second term of the cost model.
- In the model of `Credit` (a hardware hypothesis: the chip holds at most c blocks' encodings, and a
  read is computed from an encoding on the chip): a sequence of reads forces at least `credit` loads
  under every policy and every cut into windows (`credit_le_loads`). ONE execution of a policy. It
  bounds traffic (a share of memory bandwidth), not space.

## (iii) How Verity would use it

A developer declares the events and the chip's capacity; an accepted period reports, for the reads of
credited blocks, `credit` loads, each one block of memory traffic or one encode. The parameter point
is `Numbers`: free = T/E + (1/4)·min(1, 4E/L), 1.3% at E = 10 s for 25-minute data, 3.0% at 4.5 s for
5-minute data. The first missing hypothesis is `Region` for the deployed codec and H; the second is the
hardware hypothesis of `Credit`; the third is a codec at 4.5 to 10 s an encode, which does not exist.
The graph takes the events as declared: Core lacks a loop whose length a party decides during the run. -/
