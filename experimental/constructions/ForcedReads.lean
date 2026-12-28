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
The run is P declared passes, each closed by its own sample coin, which opens t of its R reads. A write
carries one block: a word below Q, the codec's domain (`Device.dataWord`; K bits at Q = 2^K).

## (i) What the prover has to solve

To be accepted while loading few bits, the device must give a sampled read the digest of an encoding
it has not loaded. What is fixed before what, ONE execution, no assumption (`fixed_before`): a
commitment before its key, a read's block before its seed, every digest before its pass's sample coin;
the openings after it. Under both resealing rules (keys expire; new data waits) a credited block's
commitment is fixed before every key in use (`credited_commitment_before_key`), and, ONE pair of
executions under the hardware bound, so is its data (`credited_data_before_keys`, `run_data_before_key`).
Without either rule the stacker is accepted (`without_keys_expire`, `without_new_data_waits`): a device
whose earlier write commits one block's encoding as another block's data, so that a decode of the
second gives the first's encoding with no load (`Toy.stackDecoderOn`; over two passes of Core's graph,
`Toy.stackedPasses`, evaluated). A writer whose block is two encodings at once is rejected, since a write
carries one block (`Toy.wideDecoder`, evaluated).

## (ii) What acceptance establishes

- THE HEADLINE (`headline_rules`), a COUNT over x = (M, y_1 … y_P) of ONE run of Core's graph
  (`passGraph`) against the prover the devices induce (`inducedRun`). M: any word below Q for each
  (block, key) pair. y_p: R seeds uniform among Z, their digests, a sample coin uniform below `coins`.
  The prover in each pass is any device (`Device`): it carries in `space` bits, any function of M and
  all before, then takes under 2^a steps (loads of b bits, forward calls, decode calls, H anywhere, its
  next word). Off a share P·[(1 − (e+1)/R)^t·(1 + R^t/coins) + R/D + (R+1)·(Y+1)·2^-s + R·P·(2^a + R)/Z],
  an accepted run with no collision opened loads in every pass at least
  K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the credited pairs its reads name (`runShort`).
  Hypotheses by kind:
  - hardware bound (`hard`, `Device.Hardware`, with `work`, `count`): what the device carries into a
    pass is one of 2^space values and varies only with the words under keys drawn before the pass; what
    a load or forward call tells it varies only with the words under keys drawn by then; at most F
    forward calls and under 2^a steps a pass. These bound what the hardware holds and what reaches it,
    not what the device computes: every other part of it is any function;
  - enforced by the protocol: R1, keys expire (`expire`, `KeysExpire`: a property of the declared
    re-keys); R2, new data waits (`waits`: the verifier credits a pair only when its block's data has
    been committed for P), of pairs under keys in use (`current`). Neither is a hypothesis on the device;
  - no assumption: each pass's writer is the run's (`writer`, `RunWriter`: it names which writer a pass
    has and restricts no device); the sample, error (1 − (e+1)/R)^t·(1 + R^t/coins) a pass;
  - primitive idealized: the codec, a uniform permutation under each key; the decode calls answered
    with a pair's data are of at most Y pairs in use (`decodable`, `opened`), any other is answered by
    `away`, fixed outside the count; error (R+1)·(Y+1)·2^-s a pass;
  - primitive idealized: H, a random function; R/D a pass for digests, R·P·(2^a + R)/Z for seeds that
    clash, repeat or are called early; in a pass, H at an earlier pass's seed is answered by a function
    fixed outside the count (`headline_charged`: answered by the run's H, each call charged as a load);
  - a break returned: a collision of the commitment opened (`opensCollision`).
- `headline`, the lemma it is: the same count over any family of memories, given `whole`, `fixed` (a
  decode of a credited pair is constant over the family) and `Timed`. `under_rules` gives `whole` and
  `fixed` on each class of memories that fix the words off the pairs in use; `count_classes` sums them.
- THE JOIN (`join_passes`), ONE execution, no assumption: in every pass that opens no collision and whose
  seeds are distinct and new, every sampled read carries H of the encoding it is of; so a short run has
  a short pass (`run_short`), counted given all before it (`pass`, `passes_count`).
- THE WRITER (`writers_agree`), ONE execution: with `RunWriter`, a decode call returns the data the run's
  codec carries to the pair's word.

## (iii) How Verity uses it

`point`, a COUNT, `headline_rules`' value over every memory: P ≤ 2^64 passes, R ≤ 3·2^20 reads of K-bit blocks (96 GiB at
K = 2^18 bits), digests and seeds of 256 bits, t = 4096·128 reads sampled, under 2^40 steps and at most
2^19 pairs in `opens` a pass, e = 767, s = 170: a share at most P·2^-126 of executions. `point_bits`, ONE
execution off that share: the bits of memory a pass does not load are at most `space` + 3.05% of memory,
at an encode of 4.5 s, a pass of 67 ms and a re-key period of 18 s (11% at the 32 s encode of
`codec_32_seconds_bits`); `figure_3_05`, `figure_11` say it in a reader's units. Not: 96.95% loaded
whatever `space` (`not_without_space`); 3.05% at the 32 s codec (`not_3_05_at_32_seconds`).
Verity's memory accounting would take it as its bandwidth probe (`Rounds.memoryAccounting`), supplying
the premise `hard` of Core's `Verity.PoUB.traffic`. The first missing hypothesis is that premise
itself: `hard` is about every computation of Core's evaluation model, and the headline is a COUNT about
the device under two idealized primitives; no theorem turns the one into the other.
Do not conclude: that a real codec or hash meets the idealizations (no codec encodes in 4.5 to 10 s);
that time is bounded (the model counts loads and calls, not seconds); that P or the events are chosen by
the run (Core lacks a loop whose length a party decides: they are declared); that `space` is small; that
an honest run is accepted at the parameter point (no completeness theorem for the honest device yet).
Open (`Open.lean`), each by kind and neither a hypothesis of the headline: `Region`, the count for a
concrete codec and H, where work is gates, a property of a concrete primitive (an explicit circuit lower
bound) that the headline replaces by its two named idealizations; it holds at no bound below 1/#runs at
`space` the digest's width (`region_floor`). `Search`, decode calls against the true inverse, an
idealized primitive's error (t calls name a hidden word on a share at most t/(q − t)), which
`decoded_true` adds to the count; evaluated at q = 4 and nonzero there (`Toy.search4`). -/
