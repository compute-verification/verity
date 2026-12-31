module

public import constructions.ForcedReads.Respond
public import constructions.ForcedReads.Instance
public import constructions.ForcedReads.Synchronous
public import constructions.ForcedReads.Snapshot
public import constructions.ForcedReads.Numbers
public import constructions.ForcedReads.Charged
public import constructions.ForcedReads.Open
public import constructions.ForcedReads.Frontier
public import constructions.ForcedReads.Runs
public import constructions.ForcedReads.Resealed
public import constructions.ForcedReads.Point
public import constructions.ForcedReads.Figures
public import constructions.ForcedReads.Writers
public import constructions.ForcedReads.Complete
public import constructions.ForcedReads.Satisfiable

/-! # Forced memory reads

The prover commits to block B before the verifier gives the write challenge σ. The block's
encoding E = Encode(σ, B) stays available until a write or rekey supersedes it. A read names
a block before its own challenge s. The local program returns (Decode(σ, E), H(s, E)).
Only the digest travels on the read turn.

The protocol specifies the word equations in `Scheme.respond_encode` and
`Scheme.rekey_encode`. `Read.checks_iff` characterizes an opening. The finite
programs in `Respond.lean` take explicit programs for decoding, encoding and
hashing. Their correctness follows from the component equations. For a fixed
snapshot, `reads_eq` preserves order and repeats. The protocol controls when
each challenge is released.

`passGraph` is Core's message graph for a declared sequence of passes. Pass `[events]`
for one pass. The honest prover sends `Held.before` before each coin and uses
`Held.advance` to obtain the reply and updated memory. `honestReply` replays a delivered
prefix. `honestRun` produces the full transcript and final memory using the same steps.
Each read keeps its original encoding for opening, even across a rekey.
`honest_accepts` proves acceptance for a completed run. `complete` proves acceptance
on the live graph given valid sizes and addresses. Replay costs remain unpriced.

## Synchronous bandwidth accounting

A `Synchronous.Schedule` gives the number of blocks and the reads and writes
in each encoding cycle. `Schedule.events` initializes every slot, then
re-encodes the whole store at the start of each cycle. All initial commitments
precede the first cycle's keys. Each read names its slot before its challenge.
One cycle uses one batch of the underlying forced-read exchange.

`Synchronous.run` takes an honest prover plan and a source of live verifier coins.
Write numbers include initialization and continue across cycles. Read numbers
restart in each cycle. Each cycle containing reads needs at least one opening.

`Synchronous.eligibleReadsAfterCheck` validates the transcript and returns eligible slot
indices in order, including repeats, grouped by cycle. A write excludes later
reads of that slot until the next cycle, even if it rewrites the same data.
`Synchronous.verdict_spec` shows that every accepting verdict passes the forced-read
check and applies the chosen credit function to those lists.

Run `lake exe forced-reads --live` to count distinct eligible blocks per cycle.
The demo repeats four reads three times. The default groups the first eight
reads into one cycle and the last four into another. Use `--period 1` for four
reads per cycle. This example assigns no physical traffic to a credit.
The timed model below uses its own key expiry and credit rules.

`Snapshot.bounds` connects the distinct-slot verdict to the address
and receipt circuit in one read-only cycle. The example uses a common
key bit, independent uniform data bits and challenges, XOR receipts
and full openings. With more than half the draws correct, credit for
k slots requires k saved bits. A fixed address sequence also forces
one gate per receipt. With chosen addresses, `Snapshot.twoSlots`
earns one credit on three quarters of draws by sending the challenge
back unchanged. Preparation and openings are outside that gate count.

`Snapshot.shared` fixes the plaintexts instead. Only the shared key
and the challenges vary. Each address may depend on earlier challenges.
For a cache containing both bits, let t count the less frequent bit.
`SharedSeed.frontier` gives the minimum AND/XOR gate count for k credits
as max(0,k−t) with one saved bit. For a constant cache it is the number
of reads. The circuit can depend on the fixed cache.

## (i) What the prover has to solve

- The declared events, their times and the scheme are parameters fixed before the run.
- `pass_messages_fixed` holds for any one prover across all passes. The first m messages
  depend only on the challenges issued in those m turns, including pass closes. Each
  commitment precedes its key, each block choice precedes its read challenge and all
  digests in a pass precede that pass's sample. `messages_fixed` specializes to one pass.
- Under both resealing rules (keys expire; new data waits), before every key in use: a credited block's
  commitment, on the same runs of one pass, no assumption (`credited_commitment_before_key`); and its data,
  for a pass's device, hardware bound `Causal` (`credited_data_before_keys`).
- Over the passes, for the prover that devices induce, hardware bound `hard`: the data of every write before
  that write's key (`run_data_before_key`).

The examples `without_keys_expire`, `without_new_data_waits` and `Toy.stackedPasses`
show why both resealing rules matter. For a codec that separates keys, a word fixed
before the write challenge can encode a given block under at most one key
(`carries_at_most_once`, `Toy.sloth_separates`). If the codec uses the challenge
only at the last step, one intermediate word can serve every key (`late_shares_work`).

## (ii) What acceptance establishes

`passes_fix_digests` gives `Read.Holds` for every sampled read. Apply `Read.Holds.result`
to recover the block and digest equation. Proving that a concrete digest required E on
particular wires remains open. The count below uses idealized primitives and a device model.

- THE HEADLINE (`headline_rules`), a COUNT over every memory M (any word below Q for each pair) and each
  pass's coins (R challenges uniform below Z, their digests, a sample coin below `coins`), of ONE run of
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
  - primitive idealized, H: a random function; error R/D + R·P·(2^a + R)/Z a pass. A separate function fixed before
    the count answers calls at an earlier pass’s challenge.
  - break returned; bounded by the finder's success κ: the executions on which `findBreak` returns a
    collision of the commitment opened (`findPassBreak` at a pass, `findOpeningBreak` at two openings of a read,
    `same_data_or_collision`), as a `Common.Collision`. Nothing bounds κ yet for a concrete commitment.
    `headline_unbroken` is the count on the other executions, with no κ.
- `headline_charged` also covers devices that query H at an earlier pass's challenge.
  The model charges each such query as a load and uses the current run’s H (`charged_answers`).
  This theorem takes three hypotheses directly. At every history, the encoded words on the
  credited and opened pairs are jointly uniform across the memory family (`whole`). For a
  fixed message history, decoded data on credited pairs agrees across the family (`fixed`).
  Which writes belong to the writer is independent of the memory (`timed`).
- `writers_agree` relates decoded data to the data written, assuming the same writer
  in each pass and no rekey before a block is written.
- COMPLETENESS (`complete`). The honest prover passes for every sequence of challenges
  when the values fit their declared widths (`Sizes`) and the plan names written blocks (`Names`).
  The two inverse laws are part of `Codec`.
- SATISFIABLE (`satisfiable`): `headline_rules` at one pass of a 64-bit block, every hypothesis proved;
  its error exceeds one, so no security is read from it. ONE execution by kernel evaluation: the honest
  device's run is accepted and not short (`honest_run`); one that loads nothing is refused (`short_refused`).
- The ideal count leaves the concrete codec and hash open. A separate
  circuit example (`Masked.region`) instantiates `Region` with a full-width XOR response.

## Receiver tradeoffs in a small example

`security/Proofs/Examples/Transfer/Reads.lean` fixes one circuit across draws.
The following bounds require success on strictly more than half the draws.
They apply to any gates with one output bit. The matching circuits use one gate
per XOR and succeed on every draw.

* `Reads.encodingFrontier` gives the receiver the plaintext and write mask, independent
  uniform n-bit words. To produce their XOR it needs at least n saved bits and gates
  in total. The saved bits may encode any joint function of the two inputs.
* `Reads.selected` prices any fixed subset of a fixed schedule. It takes one
  pre-challenge bit per distinct selected address and one gate per selected
  response. The circuit sees all challenges, including those outside the subset.
* `Reads.passiveFrontier` fixes the data before drawing the write key. For m requests
  to n distinct encoded bits with independent read challenges, the receiver needs at
  least n bits of retained state and deliveries together, and m gates. The whole delivered
  vector is fixed by the key. Challenge-dependent address selection is outside this
  case. Fan-out within the window is free. A repeated request adds work and may
  reuse an earlier delivery.
* `Reads.frontier` allows the sender to see the challenges. For one use of each bit,
  s retained bits, w gates and r delivered bits suffice exactly when s + r ≥ n
  and w + r ≥ n. One delivered response bit can count toward both inequalities.
* `Masked.physical` transfers the last pair of inequalities from one checked opening
  and fixed digest wires to a legal pebbling with specified local inputs and placement.

`TwoReads.alone` specializes the declared function to two requests with
unit-cost AND and XOR. Exact answers require two gates and one saved bit
per distinct address. `TwoReads.optimal` shows that at two gates each
requested bit must itself be available on a saved input wire.

These experiments use different available inputs. Their costs cannot be added.
The response reveals the low n encoded bits given the challenge. This exercise
does not establish a storage requirement for the deployed protocol.

## (iii) How Verity uses it

`point`, a COUNT, `headline_rules`' value over every memory: P ≤ 2^64 passes, R ≤ 3·2^20 reads of K-bit
blocks (96 GiB at K = 2^18 bits), digests and challenges of 256 bits, t = 4096·128 reads sampled, under 2^40
steps and at most 2^19 pairs in `opens` a pass, at least R^t possible sample challenges, e = 767, s = 170: a share at most P·2^-126 of
executions, and κ more. `point_bits`, ONE execution off that share: the bits a pass does not load are at most
`space` + 3.05% of memory, at an encode of 4.5 s, a pass of 67 ms, a re-key period of 18 s and a quarter of memory
rewritten every 5 minutes (11% at an encode of 32 s, `codec_32_seconds_bits`; no codec with a 4.5 s encode exists); `figure_3_05`, `figure_11` say it in a reader's units, each a value of
`point`. The re-key period P is at least E/g, E an encode of all memory at full compute and g the share of compute that
re-keys (`keys_expire_needs_period`). At g = 1/4, a pass of 67 ms and a quarter of memory rewritten every L, the memory
encoded again or not yet credited is under 1.35% (E = 10 s, L = 25 minutes), 3.05% (4.5 s, 5 minutes) and 16.5% (0.8 s,
10 s), each E the best on a grid to 30 s (`Numbers.best_encode_time`); at the existing codecs under 11.5% (32 s) and
25.5% (121 s) at 5 minutes, 2.35% and 8.15% at 25 (`Numbers.points_bounds`). Not: 96.95% loaded whatever `space` (`not_without_space`); 3.05% at 32 s (`not_3_05_at_32_seconds`).
Verity's memory accounting would take it as its bandwidth probe, the premise `hard` of Core's
`Verity.Accounting.traffic_of_work_limit`: A ↛[eval, E, c, k] Z, no circuit of c gates reading A and k bits of any function
of the execution computes Z on every execution of E. For the intended codec and H,
we need a bound on how often a circuit with c gates can answer the sampled reads
given the carried state, the pass's coins and k extra bits. The single-read
`Region` statement has no extra traffic budget. Its held state is fixed before
the challenge, whereas Core's extra bits may depend on the challenge. The headline
counts calls to idealized primitives. Converting calls into gates remains open.
Do not conclude: that a real codec or hash meets the idealizations; that time is bounded (loads and
calls are counted, not seconds); that P or the events are chosen in the run (they are declared); that
`space` is small. -/

@[expose] public section
