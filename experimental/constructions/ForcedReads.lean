import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Charged
import constructions.ForcedReads.Open
import constructions.ForcedReads.Runs
import constructions.ForcedReads.Valley
import constructions.ForcedReads.Figures
import constructions.ForcedReads.Writers
import constructions.ForcedReads.Young

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the prover holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
The run is P declared passes, each closed by its own sample coin, which opens t of its R reads.

## (i) What is fixed before what

- ONE strategy as its coins vary, no assumption: the first m messages are a function of the coins among
  them (`fixed_before`): a commitment before its key, a read's block before its seed, every digest
  before its pass's sample coin; the openings after it.
- Under both resealing rules (keys expire; new data waits) a credited block's commitment is fixed before
  every key in use (`credited_commitment_before_key`); without either rule the stacking run is accepted
  (`without_keys_expire`, `without_new_data_waits`).
- ONE pair of executions, hardware `Hardware` on each pass's device and the run's writer (`RunWriter`): a
  write's data does not vary with the words under its key or a later one (`run_data_before_key`), nor,
  under both rules, a credited block's with the word under any key in use (`credited_data_before_keys`).

## (ii) What acceptance establishes

- THE HEADLINE (`headline`), a COUNT over x = (M, y_1 … y_P) of ONE run of Core's graph (`passGraph`)
  against the strategy the devices induce (`inducedRun`). M: a K-bit word for each (block, key) pair, of
  a family. y_p: R seeds uniform among Z, their digests, a sample coin uniform below `coins`. The prover
  in each pass is any staged device and writer (`Device`): it carries in `space` bits, any function of M
  and all before, then takes under 2^a steps (loads of b bits, forward calls, decode calls of the pairs
  `opens`, H anywhere, its next word). Off a share P·[(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D +
  (R+1)·(Y+1)·2^-s + R·P·(2^a + R)/Z], Y ≥ #opens, an accepted run with no collision opened loads
  in every pass at least K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the credited pairs
  its reads name (`runShort`). Hypotheses by kind:
  - hardware: `space` bits outside the audited memory at each pass boundary; the device learns of M only
    by loads, decode calls and at most F forward calls a pass (`work`); under 2^a steps a pass;
  - the codec idealized as a uniform permutation: the family is whole on the credited and decoded pairs
    (`Whole`), and a decode call away from the pair's word is answered by a function fixed outside the
    count; error (R+1)·(Y+1)·2^-s a pass;
  - H idealized as a random function: R/D a pass for digests (`digests_need_encodings`), R·P·(2^a + R)/Z
    for seeds that clash, repeat or are called early (`clash_rare`, `reused_rare`, `early_rare`); in a
    pass, H at an earlier pass's seed is answered by a function fixed outside the count;
  - no assumption: the sample of t reads, error (1 − (e+1)/R)^t·(1 + R^t/coins) a pass (`sampled_any`);
  - a break returned: a collision of the commitment opened (`opensCollision`);
  - on the data (`fixed`): a decode of a credited pair returns the same over the family; a pair of
    `opens` not credited (young) may vary, counted by Y (the stacker with its decoded pair young is
    not short, `Toy.stacker_writer`; an honest device decoding a young pair is accepted, `youngHonest`);
  - a restriction on what earlier passes put out (`YoungWriter`): at a young pair the writer's data are
    K-bit words (`YoungData`), and whether a write is the writer's does not vary with M. The second
    half holds of the run's writer (`youngWriter_of_run`); the first does not follow from the rules or
    `Causal`: a writer whose young block's data is two credited encodings at once is accepted and
    short (`Toy.wide_not_writer`, evaluated). A write that takes a K-bit block would remove it.
- THE RULES (`under_rules`), ONE family: under both rules and `Causal` (`history_causal`), the memories
  given the words under keys no longer in use are whole on the credited and decoded pairs and give
  `fixed`, when the credited pairs and the decoded ones not credited are in use, and each credited
  decoded pair's block is credited. Without a rule the count fails: two passes accepted on every coin,
  K bits loaded a pass for two credited pairs (`Toy.stackedPasses`, evaluated).
- THE JOIN (`join_passes`), ONE execution, no assumption: in every pass that opens no collision and whose
  seeds are distinct and new, every sampled read carries H of the encoding it is of; so a short run has
  a short pass (`run_short`), counted given all before it (`pass`, `passes_count`). Any strategy: an
  opened read carries H(seed, Encode(key, B)) for data B its commitment opens to (`passes_fix_digests`).
- EARLIER SEEDS (`headline_charged`), a COUNT: the headline's bound for a device answered by the run's H
  at earlier passes' seeds, each such call charged as a load of b bits; its answers are then the run's
  (`charged_answers`, ONE execution).
- THE WRITER (`writers_agree`), ONE execution: with `RunWriter`, a decode call returns the data the run's
  codec carries to the pair's word. Without it, do not read a decode as the verifier's inverse.

## (iii) The parameter point, and how Verity would use it

`valley`, a COUNT, the headline's value: P ≤ 2^64 passes, R ≤ 3·2^20 reads of K-bit blocks (96 GiB at
K = 2^18 bits), digests and seeds of 256 bits, t = 4096·128 reads sampled, under 2^40 steps and at most
2^19 pairs in `opens` a pass, e = 767 reads missed, s = 170 bits: a share at most P·2^-126 of executions.
`valley_bits`, ONE execution off that share, arithmetic: the bits of memory a pass does not load are at
most `space` + 3.05% of memory, at an encode of 4.5 s, a pass of 67 ms and a re-key period of 18 s
(11% at the 32 s encode of `codec_32_seconds_bits`). The memory audit credits each pass K·d − space −
b·F − slack bits (`period_forces`, `Numbers.valleys`).
In a reader's units, one statement each (`figure_3_05`, `figure_11`): 96 GiB of memory, at most 2^64
passes, 2^19 reads sampled and at most 2^19 pairs decoded a pass; short runs at most 2^-62 of all
executions; in any other accepted pass the bits not loaded are at most `space` and 3.05% of memory (4.5 s
encode), 11% (32 s). Not: 96.95% loaded whatever `space` (`not_without_space`); 3.05% at the 32 s codec
(`not_3_05_at_32_seconds`).
Do not conclude: that a real codec or hash meets the idealizations (no codec encodes in 4.5 to 10 s);
that time is bounded (the model counts loads and calls, not seconds); that P or the events are chosen by
the run (Core lacks a loop whose length a party decides: they are declared); that `space` is small.
Open (`Open.lean`), each by kind and neither a hypothesis of the headline: `Region`, the count for a
concrete codec and H, where work is gates, a property of a concrete primitive (an explicit circuit lower
bound) that the headline replaces by its two named idealizations; it holds at no bound below 1/#runs at
`space` the digest's width (`region_floor`). `Search`, decode calls against the true inverse, an
idealized primitive's error (t calls name a hidden word on a share at most t/(q − t)), which
`decoded_true` adds to the count; evaluated at q = 4 and nonzero there (`Toy.search4`).
Proved, no longer open: H at earlier seeds (`headline_charged`) and decodes of young pairs (`headline`).
Order: Codec, Protocol, Honest, Expiry, Sound, Count, Staged, Encoding, Digests, Scripted, Device, Rules,
Seeds, Join, Writers, Passes, Headline, Runs, Young, Earlier, Charged, Valley, Numbers, Figures, Instance, Open. -/
