import constructions.ForcedReads.Headline

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed
(Expiry). A sample coin opens some reads. The sequence of events is declared.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`). So a block's commitment is fixed before its key and every later coin
  (`commitment_before_later_coins`); a read's index, commitment and key before its seed; every digest
  before the sample coin; the openings after it.
- Under both resealing rules every credited block's commitment is fixed before every key in use
  (`data_before_keys`, `credited_commitment_before_key`); without either rule a sequence violates it and
  the stacking run is accepted (`without_keys_expire`, `without_new_data_waits`, `Toy.stacker`).
- After a key the prover still chooses its reads, later data (stacking) and what it retains.

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions: the memories of a family, the digests of the n
blocks' encodings at a pass's fresh seeds, and the sample coin. The executions that are accepted although
the device loads fewer than B − space − b·F − (a·n + c'·e + s) bits are at most a share
(1 − (e+1)/n)^t + n/D + 2^-s. B: the credited encodings' bits; space: bits the device holds when the pass
starts; b·F: bits of forward answers; a = log2 of the device's calls, a block; c' = a block's bits +
log2 n + 1, a missed block. Hypotheses by kind:
- idealized primitive, the codec's permutation (the family has 2^B members), error 2^-s; proved for one
  point of each key's permutation and data that does not vary with the keys in use (`keyed_whole`), which
  is what (i) gives for credited blocks; argued, not proved: that the rest of a uniform permutation
  (decodes, encodes of other words) tells no more. A stacked block is not free (`determined`);
- idealized primitive, H a random function at each read's fresh seed, error n/D (`pass_hashed`: a pass's
  digests are its encodings, at log2 (t+1) bits a block);
- no assumption, the uniform sample of t reads, error (1 − (e+1)/n)^t (`sampled`, `sample_catches`); a
  read not opened is bounded through this and nothing else;
- hardware: the device learns of the memory only by loads and forward calls (`Traffic`); at most F
  forward calls fit in a pass (`work`);
- a `Prop` still to be proved, `join`: for every execution, if the run is accepted then every sampled
  read i carries the digest the device sent for block i, and it is H of block i's encoding.
The parameter point: at 3·2^20 blocks of 2^18 bits, 256-bit digests, 4096·128 reads opened and
s = 128 the share is at most 2^-126 (`valley_errors`), and off it the bits not loaded are at most
`space` + 3.05% of memory at E = 4.5 s, P = 18 s, 5-minute data (`valley_bits`); no codec has that E, and
for the 32 s codec it is 11% (`codec_32_seconds_bits`).
- ONE execution, no assumption: an accepted run's messages pass the check, and every read the coin opens
  carries H(seed, Encode(key, B)) for data B its commitment opens to (`run_fixes_digests`).
- ONE execution, a break returned: two openings hold the same data or collide (`same_data_or_collision`).
- COUNT over a read's seed, error c/#seeds, c a property of H: a digest fixed before the seed
  (`digest_before_seed`). COUNT over a key, error 1/#keys, for a key-separating codec (a `Prop` of the
  codec, proved for the toy): no credited block carries another's encoding (`carries_at_most_once`).
- COUNT, one read, both primitives idealized: answered share at most 1 − (e+1)/n·(1 − 2^-s) + 1/D when
  space + a·n + c·e + s ≤ n·log2 q (`region_ideal`). ONE execution of a policy, hardware (a chip of c
  blocks): reads force `credit` loads (`credit_le_loads`).

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_ideal`, `Numbers.valleys`). The first
missing hypothesis is `join`. Open, with exact statements:
1. `join`: ∀ strategy σ and device, ∀ execution (E, v, coin): verdict = accept → ∀ i sampled, the
   transcript's digest of read i is the device's, read i names block i, Encode(key i, B i) = E i and
   H(seed i, E i) = v i. It needs the strategy and the device to be one prover, which Core's execution
   does not express.
2. Decode: for a uniformly random permutation and every retained function of it, the device given the
   true inverse and the one given `Ideal.decoded`'s differ on at most a share calls/q of executions.
3. Passes across a re-key: for two passes with the blocks of a set R re-keyed between them, the bits
   loaded in both are at least 2B − space − b·(F + F') − slack off the same errors; the headline is one
   pass under fixed keys.
4. Core's correction code costs (n·q+1)^e where C(n,e)·q^e would do (`repair`, `supply` are private).
5. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s.
6. The sample coin is a number below n^t and the graph's coin turn carries 64 bits; the graph takes the
   events as declared, since Core lacks a loop whose length a party decides during the run. -/
