import constructions.ForcedReads.Instance
import constructions.ForcedReads.Numbers
import constructions.ForcedReads.Charged
import constructions.ForcedReads.Open
import constructions.ForcedReads.Runs
import constructions.ForcedReads.Resealed
import constructions.ForcedReads.Point
import constructions.ForcedReads.Figures
import constructions.ForcedReads.Writers
import constructions.ForcedReads.Complete
import constructions.ForcedReads.Satisfiable

/-! # Forced memory reads

A prover commits to blocks; the verifier keys each with a fresh seed σ and the memory holds
E = Encode(σ, B). A read names a block, gets a fresh seed s and answers h = H(s, E). Blocks are re-keyed.
The run is P declared passes of Core's graph (`passGraph`), each closed by its own sample coin, which
opens t of its R reads. A write carries one block: a word below Q, the codec's domain.

In Core's design. Computation: a block's data B (`Witness.data`). Construction: `Codec.encode`, whose additional
values T are the encodings E; `y = f x` is the codec's law `Codec.decode_encode`, that E decodes to B, proved
of the toy codec. Response: a digest of T, H(s, E) a read, with openings of the sampled reads' data, salt and
encoding. Handoff: no `Matches` theorem; missing is that a right digest puts E's bits on the prover's wires,
for a concrete codec and H (toward it, `Region`; with both idealized, `digests_need_encodings` counts it).
Program form: plain Lean functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

Fixed before each challenge:
- Before any message: the declared events and their times, and the primitives (`Scheme`), Lean parameters no
  message carries.
- In one pass, over ONE prover's runs as the coins vary, no assumption (`messages_fixed`): a
  commitment before its key, a read's block before its seed, every digest before the sample coin; the
  openings come after it. Still to be proved: the same over several passes (`passGraph`).
- Under both resealing rules (keys expire; new data waits), before every key in use: a credited block's
  commitment, on the same runs of one pass, no assumption (`credited_commitment_before_key`); and its data,
  for a pass's device, hardware bound `Causal` (`credited_data_before_keys`).
- Over the passes, for the prover that devices induce, hardware bound `hard`: the data of every write before
  that write's key (`run_data_before_key`).
Without either rule a stacker is accepted (`without_keys_expire`, `without_new_data_waits`,
`Toy.stackedPasses`); data fixed before a key is that key's encoding of a given block for at most one key, for a
codec that separates keys (`carries_at_most_once`; the toy does, `Toy.sloth_separates`). The seed must enter the
encoding first: with it last, one word gives a block's encoding under every key (`late_shares_work`). Still the prover's choice: every word it sends, and what it computes.

## (ii) What acceptance establishes

- For ANY prover, ONE execution of the passes, no assumption (`passes_fix_digests`): in every pass, each read the
  sample coin picks carries H(s, Encode(σ, B)) under its block's key when it was named, for data B the block's
  commitment opens to.
- THE HEADLINE (`headline_rules`), a COUNT over every memory M (any word below Q for each pair) and each
  pass's coins (R seeds uniform below Z, their digests, a sample coin below `coins`), of ONE run of
  `passGraph` against the prover any devices induce (`inducedRun`). Each pass's device is any functions
  (`Device`): it carries in `space` bits, takes under 2^a steps (loads of b bits, forward and decode
  calls, H anywhere, its words). The verifier credits a pair from the declared schedule
  (`declaredCredit`: key in use at the pass's time, data committed for P). Off a share
  P·[(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·(Y+1)·2^-s + R·P·(2^a + R)/Z], and κ executions more, an accepted
  run loads in every pass at least K·d − space − b·F − (a·(R + #opens) + K·e + s) bits,
  d the credited pairs its reads name (`runShort`). Hypotheses by kind:
  - hardware bound (`hard`, `Device.Hardware`; `work`, `count`): what a device carries into a pass
    varies only with the words under keys drawn before it; a load or forward call made when so many
    words are out tells it only words under keys drawn by then; at most F forward calls, 2^a steps;
  - enforced by the protocol: the declared timed schedule (`sched`, `scheduled`, `sorted`, `horizon`)
    and R1, keys expire (`expire`); R2 and the credit of pairs in use are the verifier's
    (`declared_current`, `declared_waits`), no hypothesis;
  - no assumption: each pass's writer is the run's (`writer`, `RunWriter`), restricting no device;
    the sample, error (1 − (e+1)/R)^t·(1 + R^t/coins) a pass;
  - primitive idealized, the codec: a uniform permutation per key; decode calls answered with data
    are of at most Y pairs in use (`decodable`, `opened`), others by `away`; error (R+1)·(Y+1)·2^-s;
  - primitive idealized, H: a random function; error R/D + R·P·(2^a + R)/Z a pass. A call at an earlier pass's seed
    is answered by a function fixed outside the count, not by the run's H;
  - break returned; bounded by the finder's success κ: the executions on which `findBreak` returns a
    collision of the commitment opened (`findPassBreak` at a pass, `findOpeningBreak` at two openings of a read,
    `same_data_or_collision`), as a `Common.Collision`. Nothing bounds κ yet for a concrete commitment.
    `headline_unbroken` is the count on the other executions, with no κ.
- `headline_charged` (`Charged.lean`), the same bound for a device that also calls H at earlier passes' seeds: each such
  call is charged as a load, and answered by the run's H (`charged_answers`). It is not stated under the resealing
  rules: in place of the schedule and `hard` it takes, of any credit and family of memories, that the family is whole on
  the credited pairs (`whole`) and that a credited pair's data does not vary over it (`fixed`, `timed`).
- ONE execution: what a decode call returns in the count is the data the verifier's codec carries to that word, when
  each pass's writer is the run's and no block is re-keyed before it is written (`writers_agree`).
- COMPLETENESS (`complete`), ONE execution, every size: the honest prover, which loads each block
  it writes and answers each read from memory, is accepted by `passGraph` on every coin. Hypotheses:
  sizes (`Sizes`); the codec is a codec; the plan names written blocks (`Names`).
- SATISFIABLE (`satisfiable`): `headline_rules` at one pass of a 64-bit block, every hypothesis proved;
  its error exceeds one, so no security is read from it. ONE execution by kernel evaluation: the honest
  device's run is accepted and not short (`honest_run`); one that loads nothing is refused (`short_refused`).
- Not established: a bound for a concrete codec or H (`Region`, `Search` in `Open.lean`).

## (iii) How Verity uses it

`point`, a COUNT, `headline_rules`' value over every memory: P ≤ 2^64 passes, R ≤ 3·2^20 reads of K-bit
blocks (96 GiB at K = 2^18 bits), digests and seeds of 256 bits, t = 4096·128 reads sampled, under 2^40
steps and at most 2^19 pairs in `opens` a pass, a sample coin of at least R^t values, e = 767, s = 170: a share at most P·2^-126 of
executions, and κ more. `point_bits`, ONE execution off that share: the bits a pass does not load are at most
`space` + 3.05% of memory, at an encode of 4.5 s, a pass of 67 ms, a re-key period of 18 s and a quarter of memory
rewritten every 5 minutes (11% at an encode of 32 s, `codec_32_seconds_bits`; no codec with a 4.5 s encode exists); `figure_3_05`, `figure_11` say it in a reader's units, each a value of
`point`. The re-key period P is at least E/g, E an encode of all memory at full compute and g the share of compute that
re-keys (`keys_expire_needs_period`). At g = 1/4, a pass of 67 ms and a quarter of memory rewritten every L, the memory
encoded again or not yet credited is under 1.35% (E = 10 s, L = 25 minutes), 3.05% (4.5 s, 5 minutes) and 16.5% (0.8 s,
10 s), each E the best on a grid to 30 s (`Numbers.best_encode_time`); at the existing codecs under 11.5% (32 s) and
25.5% (121 s) at 5 minutes, 2.35% and 8.15% at 25 (`Numbers.points_bounds`). Not: 96.95% loaded whatever `space` (`not_without_space`); 3.05% at 32 s (`not_3_05_at_32_seconds`).
Verity's memory accounting would take it as its bandwidth probe, the premise `hard` of Core's
`Verity.PoUB.traffic`: A ↛[eval, E, c, k] Z, no circuit of c gates reading A and k bits of any function
of the execution computes Z on every execution of E. The first missing hypothesis: for the concrete
codec and H, every circuit of c gates reading what a device carries in, a pass's coins and k bits of the
memory answers the pass's sampled reads on less than every memory and coin (`Region` at a bound below
one), an explicit circuit lower bound. The headline gives this with the codec and H idealized and work
counted in calls; no theorem turns that into gates of Core's evaluation model.
Do not conclude: that a real codec or hash meets the idealizations; that time is bounded (loads and
calls are counted, not seconds); that P or the events are chosen in the run (they are declared); that
`space` is small. -/
