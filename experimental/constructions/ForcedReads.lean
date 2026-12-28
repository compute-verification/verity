import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Open

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
A sample coin opens some reads. The events (writes, re-keys, reads) and the widths are declared. Order:
Codec, Protocol, Honest, Expiry, Sound, Count, Staged, Scripted, Device, Rules, Seeds, Headline, Numbers,
Instance, Open.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`): a commitment is fixed before its key and every later coin, a read's
  index before its seed, every digest before the sample coin; the openings come after it.
- Under both resealing rules (keys expire; new data waits) every credited block's commitment is fixed
  before every key in use (`data_before_keys`, `credited_commitment_before_key`); without either rule a
  sequence violates it and the stacking run is accepted (`without_keys_expire`, `without_new_data_waits`).
- A staged device, ONE pair of executions, hardware `Causal` (the memory holds a pair's word only once
  its key is drawn): the data put out at a write does not vary with the words under its key or a later
  one (`data_before_key`), nor, under both rules, a credited block's with the word under any key in use
  (`credited_data_before_keys`).

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions x = (z, ((M, v), coin)). Declared: any events (R
reads, at most n keys) of N blocks, and the credited (block, key) pairs. z: each read's seed, uniform
among Z. M: a memory of a family whole on the credited pairs, a K-bit word for each pair, the encoding
under the key of the data committed. v: the reads' digests, H at each read's seed and encoding. The
coin: uniform below `coins`, read modulo R^t. Each execution is one run of Core's graph against the
strategy a staged device induces (`induced`). The device is any functions: it holds `space` bits when
the run starts and then takes steps, each chosen from all it has seen: a load, a forward call, H at any
seed and word, or its next word: a write's data or salt, a read's block or digest, put out before the
next event's. With d the distinct credited pairs its reads name on the execution, the executions whose
run is accepted with no collision of the commitment opened although the device loads fewer than
K·d − space − b·F − (a·R + K·e + s) bits, or whose seeds clash or are called before their read is
named, are at most a share (1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·2^-s + R·(steps + R)/Z.
A block read under two keys names two pairs; naming costs no bits. b·F: bits of forward answers;
a = log2 of the device's steps; K·e: the words of the reads missed. By kind:
- idealized primitive, the codec's permutation: the family is whole on the credited pairs (`Whole`:
  words fixed at m of them leave a share 2^-Km), error (R+1)·2^-s. `whole_tables`: every pair, all
  sequences of words; `whole_fixed`: the pairs in use at one time, given every other word and so, under
  both rules, given the credited data ((i)). One point of each key's permutation; argued, not proved:
  the rest tells no more (item 1). Without the rules the family the stacker's data makes is not whole,
  and it is accepted on fewer bits (`stacked_not_whole`, `Toy.stackerDevice`);
- idealized primitive, H a random function: R/D for its digests (`digests_need_encodings`) and
  R·(steps + R)/Z for its seeds (`early_rare`, `clash_rare`); on every other execution each answer the
  device got is the value of the function the verifier checks with (`answers_are_hashOf`);
- no assumption, the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) (`sampled_any`), the
  only bound on a read not opened. A break returned: a collision opened (`collides`);
- hardware: the device learns of the memory only by loads and at most F forward calls (`deviceCalls`).
Counted: every strategy a staged device induces, its data included; openings any function of x.
THE PARAMETER POINT (`valley`), a COUNT, the headline's value: at most 3·2^20 reads of K-bit blocks,
256-bit digests and seeds, 4096·128 reads opened, a device of under 2^40 steps, e = 767, s = 152: a
share at most 2^-126. ONE execution off it, arithmetic: the bits not loaded are at most `space` + 3.05%
of memory at K = 2^18, E = 4.5 s, P = 18 s (`valley_bits`); no codec has that E; at 32 s it is 11%.
ONE execution, no assumption, any strategy: every read the coin opens carries H(seed, Encode(key, B))
for data B its commitment opens to, one B or a collision (`run_fixes_digests`); for the induced
strategy that is the device's digest (`join`). Also `digest_before_seed`, `carries_at_most_once`.

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_forces`, `Numbers.valleys`). Open:
1. Decode, and data the device does not pay for. Here data is a word the device puts out, so it loads
   what its data depends on, and the count holds with no rule. The rules are for data picked by a
   writer that reads the memory without loads (stacking), with a device that decodes. To prove:
   `headline` with data any function of the execution fixed before its key (as `data_before_key`) and a
   further step, decode of a pair and a word, answered with the pair's data if the word is the pair's
   and by a function fixed outside the count if not; events under both rules, d the credited pairs in
   use. By `credited_data_before_keys` a credited hit's data does not vary with a word in use; a block
   not yet credited can hold one, so its word must be loaded, not given as `whole_fixed` gives it. Then
   `Search`: t decode calls name a key's hidden word on a share at most t/(q − t) (`decoded_true`).
2. Each pass with its own sample coin, and credited pairs summed across times given the earlier words.
3. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s. The
   events are declared, since Core lacks a loop whose length a party decides. -/
