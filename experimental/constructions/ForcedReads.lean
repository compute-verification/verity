import constructions.ForcedReads.Instance
import constructions.ForcedReads.Decode

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed
(Expiry). A sample coin opens some reads. The sequence of events is declared, and so is the width of
each message's words (`Widths`): any widths.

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

THE HEADLINE (`headline_joined`), a COUNT over executions x = ((E, v), coin): a memory E of a family,
the digests v of the n blocks' encodings at a pass's fresh seeds, and the sample coin, below n^t. Each
is one run of Core's graph (n writes, n reads, the sample coin, the openings) against the strategy a
device induces (`induced`): the device is any functions; it holds `space` bits when the pass starts,
makes loads, forward calls and H calls, and its digests, with any openings, are the prover's messages.
The verifier checks with the execution's H and, at each key, a permutation carrying the committed data
to E (`schemeOf`). The executions whose run is accepted with no collision of the commitment opened,
although the device loads fewer than B − space − b·F − (a·n + c'·e + s) bits, are at most a share
(1 − (e+1)/n)^t + n/D + 2^-s. B: the credited encodings' bits; b·F: bits of forward answers;
a = log2 of the device's calls, a block; c' = a block's bits + log2 n + 1, a missed block. By kind:
- idealized primitive, the codec's permutation (the family has 2^B members), error 2^-s; proved for one
  point of each key's permutation and data that does not vary with the keys in use (`keyed_whole`), which
  is what (i) gives for credited blocks; argued, not proved: that the rest of a uniform permutation
  tells no more. A stacked block is not free (`determined`);
- idealized primitive, H a random function at each read's fresh seed, error n/D (`pass_hashed`);
- no assumption, the uniform sample of t reads, error (1 − (e+1)/n)^t (`sampled`); a read not opened is
  bounded through this and nothing else. A break returned: a collision opened (`collides`);
- hardware: the device learns of the memory only by loads and forward calls (`Traffic`); at most F
  forward calls fit in a pass (`work`). Every strategy is induced by some device with unbounded calls;
- no hypothesis on the wire: any n and D, commitments of any C bits, opened words of any O bits; the
  widths are the least that hold the values (`wire`). The coin is counted uniform below n^t, which is
  every string of the coin's turn when n is a power of two (otherwise: item 6).
ONE execution (`join`): if that run is accepted with no collision opened, every sampled read carries
the device's digest, and it is H of the block's encoding. Runs by evaluation: `Instance`.
THE PARAMETER POINT (`valley_joined`), a COUNT, the headline's value with nothing evaluated: at most
3·2^20 blocks of K bits, 256-bit digests, 4096·128 reads opened, a device of under 2^40 calls, e = 767,
s = 128: the share is at most 2^-126. ONE execution off it, arithmetic: the bits not loaded are at most
`space` + 3.05% of memory at K = 2^18, E = 4.5 s, P = 18 s, 5-minute data (`valley_bits`); no codec has
that E, and for the 32 s codec it is 11% (`codec_32_seconds_bits`).
ANY ORDER (`headline_order`), a COUNT: N blocks written, then R reads; the device names block `blk r`
at read r, any order of written blocks with repetition, the same on every execution. E is the
encodings the reads are of, two reads of one block of one encoding. The bound is the headline's with
R for n and B the bits of the DISTINCT blocks named (`order_whole`: q^d memories for d of them): a
repeated read forces nothing new, since the device may keep the encoding; it adds a to the slack and
1/D to the error, and the sample is uniform over the R reads. Same hypotheses.
ACROSS A RE-KEY (`headline_rekey`), a COUNT: both passes of one device, the m blocks of a set re-keyed
between them and read again, one coin over the n + m reads: the same bound with n + m for n and B the
old and the new encodings' bits (`rekey_whole`): a re-keyed block read again does force more.
- ONE execution, any strategy, no assumption: every read the coin opens carries H(seed, Encode(key, B))
  for data B its commitment opens to (`run_fixes_digests`), one B or a collision (`same_data_or_collision`).
- COUNT over a read's seed, error c/#seeds, c a property of H: a digest fixed before the seed
  (`digest_before_seed`). COUNT over a key, error 1/#keys, for a key-separating codec (a `Prop` of the
  codec, proved for the toy): no credited block carries another's encoding (`carries_at_most_once`).
- COUNT, one read, both primitives idealized: answered share at most 1 − (e+1)/n·(1 − 2^-s) + 1/D when
  space + a·n + c·e + s ≤ n·log2 q (`region_ideal`). ONE execution of a policy, hardware (a chip of c
  blocks): reads force `credit` loads (`credit_le_loads`).

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_ideal`, `Numbers.valleys`). Open, with
exact statements:
1. An order that varies with the execution. (a) For any ord : Fin (2^space) → Nat → Nat, the strategy
   naming block ord (seen M) r at read r, over all memories M of N blocks: the count of
   `headline_order` with B the bits of d blocks, d the least number of distinct blocks an order names.
   It needs `pass_hashed`'s encoding with the order read off the retained value. (b) Read r's block
   any function of what the device has when read r is named: `final` makes every call and then sends
   every digest, so this needs the device's calls placed between the run's messages.
2. Decode, `Search`: over the sequences of n permutations of the q words, a device of t decode calls
   names a key's hidden word (the one its inverse sends to the block's data) on at most a share
   t/(q − t) of executions. Off those the true inverse is `decoded`'s (`same_unless_found`,
   `decoded_true`); it is also why a re-keyed block's old encoding is worthless for its new one.
3. Across a re-key the count lets `seen` and pass one's loads depend on the new encodings (more than a
   device can do); each pass with its own sample coin, and a period of many re-keys, are not stated.
4. Core's correction code costs (n·q+1)^e where C(n,e)·q^e would do (`repair`, `supply` are private).
5. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s.
6. The coin when n is not a power of two: for a coin of w bits read modulo n^t, the count over all 2^w
   strings is at most ⌊2^w/n^t⌋ times the headline's count plus n^t executions a memory and digests: a
   share n^t/2^w more. Argued, not proved. The graph takes the events as declared, since Core lacks a
   loop whose length a party decides during the run. -/
