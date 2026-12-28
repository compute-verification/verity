import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Open

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
A sample coin opens some reads. The events (writes, re-keys, reads) and the widths are declared. Order:
Codec, Protocol, Honest, Expiry, Sound, Count, Staged, Encodings, Events, Scripted, Device, Rules, Seeds,
Headline, Numbers, Instance, Open.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`): a commitment is fixed before its key, every digest before the
  sample coin. Under both resealing rules (keys expire; new data waits) every credited block's
  commitment is fixed before every key in use (`data_before_keys`); without either rule a sequence
  violates it (`without_keys_expire`, `without_new_data_waits`).
- A staged device, ONE pair of executions, hardware `Causal` (the memory holds a pair's word only once
  its key is drawn). No rule: what a write commits to does not vary with the words under its own key or
  a later one (`data_before_key`), so each word is uniform given the data it encodes. Both rules: a
  credited block's data does not vary with the word under any key in use
  (`credited_data_before_keys`), and once every write has waited no write's does (`settled_under_rules`).

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions x = (z, ((M, v), coin)). Declared: any events (R
reads, at most n keys) of N blocks, and the credited (block, key) pairs. z: each read's seed, uniform
among Z. M: a memory of a family whole on the credited pairs, a K-bit word for each pair, the encoding
under the key of the data committed. v: the reads' digests, H at each read's seed and encoding. The
coin: uniform below `coins`, read modulo R^t. Each execution is one run of Core's graph against the
strategy a staged device induces (`induced`). The device is any functions: it holds `space` bits when
the run starts and then takes steps, each chosen from all it has seen: a load, a forward call, H at any
seed and word, a decode of any pair and word (free), or its next word: a write's two words, a read's
block or digest. A write commits to any function of the memory and those two words: a writer that
reads the memory without loads may pick the data. With d the distinct credited pairs its reads name on
the execution, the executions whose run is accepted with no collision of the commitment opened although
the device loads fewer than K·d − space − b·F − (a·R + a·N·n + K·e + s) bits, or whose seeds clash or
are called before their read is named, are at most a share
(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·2^-s + R·(steps + R)/Z. b·F: bits of forward answers;
a = log2 of the device's steps; K·e: the words of the reads missed. By kind:
- the resealing rules, as the hypothesis `settled`: over the family, what each write commits to does
  not vary, so a decode returns nothing of a word that varies. Both rules give it for the pairs in use
  at one time, the other words fixed (`settled_under_rules`, `whole_fixed`). With R2 dropped a stacker
  that loads one word and decodes it is accepted, on every coin, on a whole family, with K bits for two
  pairs (`Toy.stackerDevice`). If the device itself picks the data (`write` ignores the memory),
  `settled` holds with no rule;
- idealized primitive, the codec's permutation: the family is whole on the credited pairs (`Whole`:
  words fixed at m of them leave a share 2^-Km; `whole_tables`, `whole_fixed`), error (R+1)·2^-s; a
  decode away from a pair's word is answered by a function fixed outside the count, its error not
  counted (item 1);
- idealized primitive, H a random function: R/D for its digests (`digests_need_encodings`) and
  R·(steps + R)/Z for its seeds (`early_rare`, `clash_rare`); on every other execution each answer the
  device got is the value of the function the verifier checks with (`answers_are_hashOf`);
- no assumption, the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) (`sampled_any`), the
  only bound on a read not opened. A break returned: a collision opened (`collides`);
- hardware: the device learns of the memory only by loads, at most F forward calls, and decodes.
  Under `Causal` what it holds at the start does not vary with the memory: `space` is state carried
  from before the run, outside the family.
THE PARAMETER POINT (`valley`), a COUNT, the headline's value: at most 3·2^20 reads of K-bit blocks,
256-bit digests and seeds, 4096·128 reads opened, a device of under 2^40 steps, e = 767, s = 152: a
share at most 2^-126. ONE execution off it, arithmetic: the bits not loaded are at most `space` + 3.05%
of memory at K = 2^18, E = 4.5 s, P = 18 s (`valley_bits`); no codec has that E; at 32 s it is 11%.
ONE execution, no assumption, any strategy: every read the coin opens carries H(seed, Encode(key, B))
for data B its commitment opens to, one B or a collision (`run_fixes_digests`, `join`).

## (iii) How Verity would use it

A developer declares the events; the memory audit credits B − space − b·F − slack bits of traffic a
pass, with β·T/E for b·F and s·y for the young blocks (`period_forces`, `Numbers.valleys`). Open:
1. Decodes that miss: `Search`, a device of t decode calls names a key's hidden word on a share at most
   t/(q − t) of executions; off those the true inverse answers as the fixed function (`decoded_true`).
2. Credited pairs across times. `settled_under_rules` is for the pairs in use at one time when every
   write has waited, the other words fixed. A block not yet credited can hold a word in use, and a
   fixed word is free to the device: with young blocks, or pairs summed over several times, the count
   must charge those words. With it: each pass with its own sample coin.
3. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s. The
   events are declared, since Core lacks a loop whose length a party decides. -/
