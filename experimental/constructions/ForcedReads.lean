import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Open

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
A sample coin opens some reads. The events (writes, re-keys, reads) and the messages' widths are declared.
Reading order: Codec, Protocol, Honest, Expiry, Sound, Count, Device, Headline, Numbers, Instance, Open.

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

THE HEADLINE (`headline`), a COUNT over executions x = ((E, v), coin). Declared: any events, and the
block `blk r` that read r names, the same on every execution; R reads. E r is the encoding read r is
of, a memory of a family; v the digests of those encodings at the reads' fresh seeds; the coin is below
R^t. Each execution is one run of Core's graph against the strategy a device induces (`induced`): the
device is any functions; it holds `space` bits when the run starts, makes loads, forward calls and H
calls, and its digests, with any openings, are the prover's messages. The executions whose run is
accepted with no collision of the commitment opened, although the device loads fewer than
B − space − b·F − (a·R + c'·e + s) bits, are at most a share (1 − (e+1)/R)^t + R/D + 2^-s. B: the bits
of the encodings of the distinct (block, key) pairs read. So resealing forces B₁ + B_R, not 2·B₁: a
block read under two keys counts twice, a block not re-keyed once (the device may keep its encoding);
a pass is n blocks read once (`Instance` runs each). b·F: bits of forward answers; a = log2 of the device's calls, a read;
c' = a block's bits + log2 R + 1, a missed read. By kind:
- idealized primitive, the codec's permutation (the family has 2^B members), error 2^-s; proved for one
  point of each key's permutation and data fixed before the keys in use (`family_whole`, from (i));
  argued, not proved: the rest of a uniform permutation tells no more. Stacking: `determined`;
- idealized primitive, H a random function at each read's fresh seed, error R/D (`digests_need_encodings`);
- no assumption, the uniform sample of t reads, error (1 − (e+1)/R)^t (`sampled`); a read not opened is
  bounded through this and nothing else. A break returned: a collision opened (`collides`);
- hardware: the device learns of the memory only by loads and forward calls (`deviceCalls`); at most F
  forward calls fit in the run. Only strategies a device induces are counted: not one that names its
  blocks by what it has seen (item 1);
- declared: reads of one block under one key (`keyUnder`) are of one encoding (`Agrees`), which is
  nothing to show when no two reads name one block (`agrees_of_distinct`). Any R, D and widths that hold
  the values (`wire`); the coin is uniform below R^t, every string when R is a power of two (item 5).
THE PARAMETER POINT (`valley`), a COUNT, the headline's value with nothing evaluated: at most 3·2^20
reads of K-bit blocks, 256-bit digests, 4096·128 reads opened, a device of under 2^40 calls, e = 767,
s = 128: the share is at most 2^-126. ONE execution off it, arithmetic: the bits not loaded are at most
`space` + 3.05% of memory at K = 2^18, E = 4.5 s, P = 18 s, 5-minute data (`valley_bits`); no codec has
that E, and for the 32 s codec it is 11% (`codec_32_seconds_bits`).
ONE execution, no assumption. Any strategy: every read the coin opens carries H(seed, Encode(key, B))
for data B its commitment opens to (`run_fixes_digests`), one B or a collision (`same_data_or_collision`).
The induced strategy: accepted with no collision, every sampled read carries H of its encoding (`join`).
COUNTs with their own errors: a digest fixed before the seed (`digest_before_seed`, c/#seeds); no
credited block carries another's encoding (`carries_at_most_once`, 1/#keys, a `Prop` of the codec).

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_forces`, `Numbers.valleys`). Open:
1. An order that varies with the execution: read r's block a function of the held value, or of
   what the device has when read r is named. The second needs the device's calls placed between the
   run's messages: `endState` makes every call and then sends every digest.
2. Decode, `Search`: a device of t decode calls names a key's hidden word (the one its inverse sends to
   the block's data) on at most a share t/(q − t) of executions. Off those the true inverse tells one
   bit a call (`same_unless_found`, `decoded_true`).
3. Each pass with its own sample coin. Here one coin covers all the reads, and `held` and every load
   may depend on encodings under keys drawn later, more than a device can do.
4. Core's correction code costs (R·q+1)^e where C(R,e)·q^e would do. `Region` for a concrete codec;
   time is not in the model, and no codec exists at 4.5 to 10 s.
5. The coin when R is not a power of two: a coin of w bits read modulo R^t adds a share R^t/2^w.
   Argued, not proved. The events are declared, since Core lacks a loop whose length a party decides. -/
