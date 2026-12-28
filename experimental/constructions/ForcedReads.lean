import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Open

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
A sample coin opens some reads. The events (writes, re-keys, reads) and the messages' widths are declared.
Reading order: Codec, Protocol, Honest, Expiry, Sound, Count, Staged, Scripted, Device, Headline, Numbers, Instance, Open.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`). So a block's commitment is fixed before its key and every later coin
  (`commitment_before_later_coins`); a read's index, commitment and key before its seed; every digest
  before the sample coin; the openings after it.
- Under both resealing rules every credited block's commitment is fixed before every key in use
  (`data_before_keys`, `credited_commitment_before_key`); without either rule a sequence violates it and
  the stacking run is accepted (`without_keys_expire`, `without_new_data_waits`, `Toy.stacker`).
- After a key the prover still chooses its reads, later data (stacking) and what it holds.

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions x = ((M, v), coin). Declared: any events, R reads, N
blocks. M is a memory of a whole family: a K-bit word for each (block, key) pair, the encoding of the
block's data under the key; v the reads' digests, H at each read's fresh seed; the coin is uniform below
`coins` (2^w for Core's coin of w bits) and read modulo R^t. Each execution is one run of Core's graph
against the strategy a staged device induces (`induced`). The device is any functions: it holds `space`
bits when the run starts and then takes steps, each chosen from all it has seen: a load, a forward call,
an H call, or its next word, the block a read names or the read's digest, sent before the next read is
named. The executions whose run is accepted with no collision of the commitment opened and whose reads
name at least d distinct (block, key) pairs, although the device loads fewer than
K·d − space − b·F − (a·R + K·e + s) bits, are at most a share
(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + 2^-s. So resealing forces more: a block read under two keys names
two pairs, a block not re-keyed one (the device may keep its encoding); a pass names n (`Instance`).
Naming costs no bits: the names are read off the device's steps. b·F: bits of forward answers; a = log2
of the device's steps, a read; K·e: the words of the reads missed. By kind:
- idealized primitive, the codec's permutation: the family is whole (`Whole`: words fixed at m pairs
  leave a share 2^-Km; `whole_tables`), error 2^-s. That is one point of each key's permutation, for
  data fixed before the keys in use ((i)); argued, not proved: the rest of a uniform permutation tells
  no more. Stacking: `determined`;
- idealized primitive, H a random function at each read's fresh seed, error R/D
  (`digests_need_encodings`); and the seed's freshness: a call to H at a seed not yet drawn is answered
  apart from H, its error not counted (item 1);
- no assumption, the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) (`sampled_any`); a read
  not opened is bounded through this and nothing else. A break returned: a collision opened (`collides`);
- hardware: the device learns of the memory only by loads and forward calls (`deviceCalls`); at most F
  forward calls fit in the run.
The strategies counted are those a staged device induces: commitments to data fixed when the run starts;
each read's block and digest any function of what the device held and of every answer it had got when
it sent them; openings any function of the execution and the coin. Keys and seeds are words that carry
nothing here (a key's randomness is the memory's word at its pair, a seed's the digest v). Not counted:
a strategy that picks a block's data during the run (item 1).
THE PARAMETER POINT (`valley`), a COUNT, the headline's value with nothing evaluated: at most 3·2^20
reads of K-bit blocks, 256-bit digests, 4096·128 reads opened by a coin of any range that holds R^t, a
device of under 2^40 steps, e = 767, s = 128: the share is at most 2^-126. ONE execution off it,
arithmetic: the bits not loaded are at most `space` + 3.05% of memory at K = 2^18, E = 4.5 s, P = 18 s,
5-minute data (`valley_bits`); no codec has that E, and for the 32 s codec it is 11%
(`codec_32_seconds_bits`).
ONE execution, no assumption. Any strategy: every read the coin opens carries H(seed, Encode(key, B))
for data B its commitment opens to (`run_fixes_digests`), one B or a collision (`same_data_or_collision`).
The induced strategy: accepted with no collision, every sampled read carries H of its encoding (`join`).
COUNTs with their own errors: a digest fixed before the seed (`digest_before_seed`, c/#seeds); no
credited block carries another's encoding (`carries_at_most_once`, 1/#keys, a `Prop` of the codec).

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_forces`, `Numbers.valleys`). Open:
1. What a staged device is not yet. (a) Seeds in the execution: with read i's seed uniform among S
   values, the executions on which a device of t steps calls H at that seed before read i is named
   should be a share at most t/S a read; here the seed is the word i and such a call is answered apart
   from H. (b) Data picked during the run: `data` is fixed; data read from other encodings is stacking.
   (c) The count is for a declared d; crediting the pairs named on each execution is a union over
   d ≤ R, log2 (R+1) bits of s.
2. Decode, `Search`: a device of t decode calls names a key's hidden word (the one its inverse sends to
   the block's data) on at most a share t/(q − t) of executions. Off those the true inverse tells one
   bit a call (`same_unless_found`, `decoded_true`).
3. Each pass with its own sample coin. Here one coin covers all the reads, and `held` and every load
   may depend on encodings under keys drawn later, more than a device can do.
4. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s. The
   events are declared, since Core lacks a loop whose length a party decides. -/
