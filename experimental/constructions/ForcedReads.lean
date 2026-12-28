import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Open

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
The run is passes, each closed by its own sample coin, which opens some of its reads. The events and
widths are declared. The audit wants traffic in every pass: the device's state outside the audited
memory is small, so it loads the encodings again each pass. Order: Codec, Protocol, Honest, Expiry,
Sound, Count, Staged, Encoding, Scripted, Device, Rules, Seeds, Passes, Headline, Numbers, Instance, Open.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`): a commitment is fixed before its key and every later coin, a read's
  index before its seed, every digest before its pass's sample coin; the openings come after it.
- Under both resealing rules (keys expire; new data waits) every credited block's commitment is fixed
  before every key in use (`data_before_keys`, `credited_commitment_before_key`); without either rule a
  sequence violates it and the stacking run is accepted (`without_keys_expire`, `without_new_data_waits`).
- A writer and a staged device, ONE pair of executions, hardware `Causal` (the memory holds a pair's
  word only once its key is drawn, and a block's data is written before its key): the data of a write
  does not vary with the words under its key or a later one (`data_before_key`), nor, under both rules,
  a credited block's with the word under any key in use (`credited_data_before_keys`).

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions x = (M, y_1 … y_P) of a run of P passes. M: the
memory, a K-bit word for each (block, key) pair, the encoding under the key of the data committed, of a
family whole on each pass's credited pairs. y_p: the coins of pass p: its R reads' seeds, uniform among
Z, their digests, and its own sample coin, uniform below `coins`, read modulo R^t. Pass p has declared
events (R reads, at most n keys; writes at their head restate the blocks held) and credited pairs; its
run is Core's graph for them against the strategy the pass's device induces. The prover is, in each
pass, a staged device with its writer, any functions of everything before the pass: it carries `space`
bits into the pass, any function of the memory and of all before; in the pass it takes steps, each
chosen from all it has seen: a load, a forward call, a decode call (answered with the pair's data if the
word is the pair's), H at any seed and word, or its next word (a write's data or salt, a read's block or
digest); it keeps all it gets until the pass ends. With d the distinct credited pairs the pass's reads
name, the executions on which SOME pass is accepted with no collision of the commitment opened although
the device loads in it fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, or its seeds
clash or are called before their read is named, are at most a share
P·[(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·2^-s + R·(2^a + R)/Z]. One pass is `pass`; the passes
are counted one at a time, given everything before (`passes_count`). b·F: bits of forward answers;
a = log2 of the steps a pass; #opens: the pairs it decodes; K·e: the reads missed. By kind:
- hardware: the device's state outside the audited memory is `space` bits at each pass boundary; it
  learns of the memory only by loads, decode calls and at most F forward calls a pass;
- idealized primitive, the codec's permutation: the family is whole on the credited pairs (`Whole`:
  words fixed at m of them leave a share 2^-Km), and a decode call away from the pair's word is answered
  by a function fixed outside the count; error (R+1)·2^-s a pass. One point of each key's permutation;
  argued, not proved: the rest tells no more (iii.2);
- idealized primitive, H a random function: R/D for its digests (`digests_need_encodings`) and
  R·(2^a + R)/Z for its seeds (`early_rare`, `clash_rare`), a pass; on every other execution each answer
  the device got is the value of the function the verifier checks with (`answers_are_hashOf`);
- no assumption, the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) a pass (`sampled_any`),
  the only bound on a read not opened. A break returned: a collision opened (`collides`);
- on the data (`fixed`): in each pass, what a decode of a pair of `opens` returns does not vary over
  the family.
THE RULES give `whole` and `fixed` (`under_rules`): under both rules and `Causal`, for the family of
memories given the words under keys no longer in use, the credited pairs being in use and the decoded
pairs of credited blocks; every word under a key in use is counted, a block's not yet credited too.
Without a rule the count fails: a writer puts block 0's encoding as block 1's data, and in each later
pass a device that carries nothing loads block 1's encoding, decodes it and answers both reads: accepted
on every coin, K bits for two credited pairs (`Toy.stackDecoder`, by evaluation).
THE PARAMETER POINT (`valley`), a COUNT, the headline's value: P passes of at most 3·2^20 reads of K-bit
blocks, 256-bit digests and seeds, 4096·128 reads opened and under 2^40 steps a pass, e = 767, s = 152:
a share at most P·2^-126. ONE execution off it, arithmetic: in a pass the bits not loaded are at most
`space` + 3.05% of memory at K = 2^18, E = 4.5 s, P = 18 s (`valley_bits`; no codec has that E; 11% at 32 s).
ONE execution of Core's graph over passes (`passGraph`), any strategy, no assumption: in every pass,
every read the pass's coin opens carries H(seed, Encode(key, B)) for data B its commitment opens to
(`passes_fix_digests`; one pass: `run_fixes_digests`, and for the induced strategy that is the device's
digest, `join`). Also `digest_before_seed`, `carries_at_most_once`.

## (iii) How Verity would use it

A developer declares the events; the memory audit credits, each pass, K·(credited pairs read) − space −
b·F − slack bits of traffic (`period_forces`, `Numbers.valleys`). Open:
1. The join over passes. The count's pass is Core's one-pass graph with the blocks held restated at its
   head. To prove, ONE execution: for the strategy P devices induce on `passGraph` (`Scripted`'s prover
   over `closed passes`), if the run is accepted and no collision is opened, then for every pass p the
   one-pass run for `events h` against `induced (dev h)` is accepted, when the writer's data and salt of
   each restated block are those committed in the pass that wrote it. Proved for any strategy:
   `passes_fix_digests`.
2. Decode. (a) A decode of a block not yet credited is a load here, K bits charged; to prove: it pays
   for itself (`YoungDecodes`). (b) `Search`: t decode calls name a key's hidden word on a share at most
   t/(q − t) (`decoded_true`), for the true inverse in place of the function fixed outside the count.
3. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s. The
   events are declared, since Core lacks a loop whose length a party decides. -/
