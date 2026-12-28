import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Charged
import constructions.ForcedReads.Open
import constructions.ForcedReads.Runs
import constructions.ForcedReads.Valley
import constructions.ForcedReads.Writers

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
The run is P passes, each closed by its own sample coin, which opens some of its reads; P, each pass's
events and the widths are declared. The audit wants traffic in every pass. Order: Codec, Protocol, Honest,
Expiry, Sound, Count, Staged, Encoding, Digests, Scripted, Device, Rules, Seeds, Join, Writers, Passes, Headline,
Runs, Earlier, Charged, Valley, Numbers, Instance, Open.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the verifier's
  coins among them (`fixed_before`): a commitment is fixed before its key and every later coin, a read's
  index before its seed, every digest before its pass's sample coin; the openings come after it.
- Under both resealing rules (keys expire; new data waits) every credited block's commitment is fixed
  before every key in use (`data_before_keys`, `credited_commitment_before_key`); without either rule a
  sequence violates it and the stacking run is accepted (`without_keys_expire`, `without_new_data_waits`).
- ONE pair of executions of a run, hardware `Hardware` of each pass's device (it carries in any
  function of the words under keys drawn before its pass; the memory tells it a pair's word only once
  the pair's key is drawn), each pass's writer the run's (`RunWriter`): a write's data does not vary
  with the words under its key or a later one (`run_data_before_key`), nor, under both rules, a
  credited block's with the word under any key in use (`credited_data_before_keys`).

## (ii) What acceptance establishes

THE HEADLINE (`headline`), a COUNT over executions x = (M, y_1 … y_P) of ONE run of Core's graph over
the P declared passes (`passGraph`; R reads a pass, at most n keys) against ONE strategy, the one the
devices induce (`inducedRun`). M: the memory, a K-bit word for each (block, key) pair, the encoding
under the key of the data committed, of a family whole on each pass's credited pairs. y_p: pass p's
coins: its R reads' seeds, uniform among Z, their digests, and its sample coin, uniform below `coins`,
read modulo R^t. The prover is, in each pass, a staged device with its writer (`prior`), any functions
of all before the pass: it carries in `space` bits, any function of the memory and of all before; then
it takes steps, each chosen from all it has seen: a load, a forward call, a decode call (answered with
the pair's data if the word is the pair's), H at any seed and word, or its next word (a write's data or
salt, a read's block or digest; earlier writes and re-keys are restated at the head of its events,
`upTo`); it keeps all it gets until the pass ends. With d the distinct credited pairs a pass's reads
name, the executions on which the run is accepted, no collision of the commitment opened, although in
SOME pass the device loads fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, or a pass's
seeds clash, repeat an earlier pass's or are called, in the pass or an earlier one, before their read
is named (`runShort`) are at most a share
P·[(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·2^-s + R·P·(2^a + R)/Z]. b·F: bits of forward answers;
a = log2 of the steps a pass; #opens: the pairs decoded; K·e: the reads missed. By kind:
- hardware: the state outside the audited memory is `space` bits at each pass boundary; the device
  learns of the memory only by loads, decode calls and at most F forward calls a pass;
- idealized primitive, the codec's permutation: the family is whole on the credited pairs (`Whole`:
  words fixed at m of them leave a share 2^-Km), and a decode call away from the pair's word is answered
  by a function fixed outside the count; error (R+1)·2^-s a pass; argued: the rest tells no more (iii.2);
- idealized primitive, H a random function: R/D for its digests (`digests_need_encodings`) and
  R·P·(2^a + R)/Z for its seeds (`early_rare`, `clash_rare`, `reused_rare`), a pass; off them a device's
  answers are the verifier's H but at an earlier pass's read's seed (`answers_are_hashRun`, its seed
  hypothesis no call before: `later_of_calledBefore`; iii.1);
- no assumption, the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) a pass (`sampled_any`),
  the only bound on a read not opened. A break returned: a collision opened (`opensCollision`);
- on the data (`fixed`): in each pass, a decode of a pair of `opens` returns the same over the family.
THE JOIN (`join_passes`), ONE execution, no assumption: if the run is accepted, then in every pass
that opens no collision and whose seeds are distinct and no earlier read's, every sampled read carries
the pass's device's digest, H of the encoding the read is of. So a short run has a short pass
(`run_short`), counted given all before it (`pass`, `passes_count`). Any strategy: an opened read
carries H(seed, Encode(key, B)) for data B its commitment opens to (`passes_fix_digests`).
THE RULES give `whole` and `fixed` (`under_rules`): under both rules and `Causal` (for every history,
`Hardware` of each pass's device and the run's writer: `history_causal`), for the family of memories given the words under keys no longer
in use, the credited pairs being in use and the decoded pairs of credited blocks; every word under a
key in use is counted. The `space` bits carried into a pass may vary with every word under a key
drawn before it, in use or not: no rule on what is carried across a pass is needed. Without a rule
the count fails: a writer puts block 0's encoding as block 1's data; each pass a device that carries
nothing loads block 1's encoding, decodes it and answers both reads: two passes, accepted on every
coin, K bits loaded a pass for two credited pairs (`Toy.stackedPasses`, evaluated).
THE WRITER (`writers_agree`), ONE execution: with `RunWriter` and no re-key of a block never written,
the count's decode call returns the data the run's codec carries to the pair's word. `headline` does
not ask `RunWriter`: without it, do not read its decode call as the inverse of the verifier's codec.
THE PARAMETER POINT (`valley`), a COUNT, the headline's value: P ≤ 2^64 passes of at most 3·2^20 reads
of K-bit blocks, 256-bit digests and seeds, 4096·128 reads opened and under 2^40 steps a pass, e = 767,
s = 152: a share at most P·2^-126. ONE execution off it, arithmetic: in a pass the bits not loaded are at
most `space` + 3.05% of memory at K = 2^18, E = 4.5 s, period 18 s (`valley_bits`; 11% at 32 s; no such codec).

## (iii) How Verity would use it

A developer declares P and the events; the memory audit credits, each pass, K·(credited pairs read) −
space − b·F − slack bits of traffic (`period_forces`, `Numbers.valleys`). Open:
1. Earlier seeds, proved (`headline_charged`, a COUNT): the headline's count for a device that also
   queries H at earlier passes' reads' seeds, answered there by the run's H, each such query a load of
   b bits: the bound unchanged, Load grows by P·R·Q values, F counts the forward calls so answered; its
   answers are then `hashRun` (`charged_answers`, ONE execution, off the seed events).
2. Decode. (a) Young slots, proved as a count, not yet in the headline: `digests_need_encodings` counts a
   device that decodes slots whose data varies over the family (`young`: live, not credited, a word,
   returning or not alike, the same whatever is out) at (R+1)·(Y+1) in place of R+1, Y the young slots
   it may decode, budget unchanged. `pass` still asks `fixed` of every pair of `opens` (Y = 0).
   (b) `Search`: t decode calls name a key's hidden
   word on a share at most t/(q − t) (`decoded_true`), for the true inverse.
3. `Region` for a concrete codec; time is not in the model, and no codec exists at 4.5 to 10 s. Core
   lacks a loop whose length a party decides, so P and the events are declared. -/
