import Proofs.Constructions.Pouw.Relation
import Proofs.Constructions.Pouw.Verifier
import Proofs.Constructions.Pouw.Sound
import Proofs.Constructions.Pouw.Extract
import Proofs.Constructions.Pouw.Complete
import Proofs.Constructions.Pouw.Tied
import Proofs.Constructions.Pouw.Published
import Proofs.Constructions.Pouw.Runs
import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Tiles
import Proofs.Constructions.Pouw.Caught
import Proofs.Constructions.Pouw.Strategy
import Proofs.Constructions.Pouw.Example

/-!
# PoUW, the served scheme Pearl+

A prover commits salted matrix products `C = A·Bᵀ` in 64 × 64 tiles; the verifier samples tiles by their credited work
and recomputes them. Scope of the statements below: any number of retained passes and of fixed operands; a declared
version-2 record; runs not of record; an in-process challenger at epoch 0.

## (i) What is fixed, drawn and still chosen

1. **Fixed before the first challenge.** The check's parameters (`Params`: the number of samples `t`, the test flag). The
   declaration: rounds, dropped rounds, class, and the record's declared part, its header and one entry per fixed
   operand (the operand's root over its rows and their hiding bytes). The prover's strategy, any
   `Rounds.Execution.Strategy`; `Rounds.pouw` delivers the declaration to the verifier's turns only.
2. **Drawn**: the first challenge, 224 uniform bytes, the salt coin and its hiding bytes (`Coins.ofChallenge?`).
3. **Fixed by it**: the coin commitment and the salt of every retained pass, `declaredSalt`: `Coins.saltAt` of the
   challenge at the fold of the roots the declaration registers (`declaredRoots`; `AcceptedRun.salt_declared`).
4. **Chosen by the prover**: the ticket, the pass's manifest: its calls and records (real rows, kept width, excluded
   and given-up rows), every activation row, the words' root, the y roots, all hiding bytes.
5. **Drawn**: the sample's source, uniform bytes independent of the first challenge; the check numbers `t` tickets from
   SHA-512 streams of a key derived from it, within `η` of uniform tickets (`SampleWithin`).
6. **Chosen by the prover**: the openings of the asked tiles only, which it may form on demand.

## (ii) What acceptance establishes

* **One execution, no assumption** (`play_opened`, `AcceptedRun.opened`): every asked tile was opened and satisfies
  `TileEquation`: its rows open against the call's A root, the operand's root and the transcript root; the words
  formed under the salt and SHA-512's noise hash to the opened leaf; the per-row rules hold; the inert work is within
  1/400 of the credit or the tile is credited nothing; y is the words' unscale.
* **One execution, an explicit break** (`AcceptedRun.salt_tied`): every pass's salt is `saltAt` of the first challenge
  and the pass's operands' root, or two messages hashed in checking the salt coin's openings collide (`CoinCollision`).
* **One execution, explicit breaks** (`AcceptedRun.salt_declared`): on a declared version-2 record, every retained
  pass commits exactly the operands the declaration registers, under the registered roots, and its salt is
  `declaredSalt` of the first challenge and the declaration; or the run exhibits `CoinCollision`, two passes' different
  operands' roots with one salt (`SaltCollision`, of `saltOf`), or two passes' different sets of roots with one fold
  (`FoldCollision`, of `weightsRoot`). That each pass states the operands its calls read is proved of `load`
  (`load_stated`).
* **A probability over the sample, no assumption but explicit breaks** (`sound`, `sound_tied`, `sound_credit`): for
  every strategy, declaration and first challenge, over `t` uniform tickets, an accepted run leaves the tiles that are
  not good more than `epsilon t X DELTA` of the tickets with probability at most `DELTA` = 1/100 (`X` the run's samples
  over the bound), or two of the strategy's openings collide (`Rewound`), or `CoinCollision`. A tile is good at the
  values the strategy would open (`Strategy.good`), a property of its replies over all samples.
* **A probability over the sample's source, an idealized primitive as an error term** (`sound_of_sampleWithin`,
  `sound_play`): the same about Core's `play`, at `DELTA + η`; `η` is the SHA-512-derived sample's distance from
  uniform, which nothing here bounds (`η = 1` always holds, `η = 0` is the ideal stream).
* **A probability over both challenges** (`sound_play_joint`, `sound_play_tenth`): the first challenge uniform too, the
  run's own conditions inside the event, at `DELTA + η`. `sound_play_joint_declared`: the same on a declared
  version-2 record with the tiles' salt the function `challengeSalt` of the declaration and the first challenge's
  bytes, the three collisions of `salt_declared` and `Rewound` excluded inside the event; `OneOperand` is not a
  condition there.
* **Across executions, no assumption** (`weightsRoot_of_declaration_operands`): two accepted runs on one declared
  record commit the same operands under the same roots.
* **Numbers** (`Numbers.lean`, kernel evaluation): at the configurations' 3 samples ε is 78.4556532%; 44 samples are
  the first certified under 1/10 (9.9371981%) and 90 under 1/20 (4.9881494%); one sample gives 99.0000001%.
* **An honest run** (`Prove/`, compiled evaluation by `pearl-prove`, not the kernel): accepted through `pearl` under
  Core's `play`, with and without the declared record, from three first challenges. At 16 tiles and 44 samples, depth
  2,048: no sample over its bound, ε = 9.9371981%, so `sound_play_tenth` speaks of it; credited 30,144,511 of
  33,554,432 multiply-accumulates. At depth 1,024 and 1,024 columns one honest tile is over its bound (a row's replayed
  debit 240 against its cap 236): the per-row inert-work bound there leaves room for five flagged atom-words a row.
  Such a tile is credited nothing and raises ε, here to 27.1405671%; that honest tiles keep the bound at a given rate
  is the deployed assumption `HonestTileInertBoundRate`, not proved.

## (iii) How Verity uses it

No Lean application yet. `sound_play` is about values behind the ticket, and supplies no hypothesis of Core's
accounting. First missing: a statement free of this package's run types (`AcceptedRun`, `TicketShare`), and Core's
reading of the tiles' equations as computations.

## Not established

That the values behind the ticket were computed, or held, before the sample was seen: every statement holds equally of
a prover that forms each sampled tile's opening on demand. A bound on `η`. A verdict of record. A reduction of
`SaltCollision` (two inputs of a 32-byte SHA-512 stream) or `FoldCollision` to a SHA-512 collision.

## Boundary, where it differs from deployment

The first challenge reveals the salt coin, where the deployed challenger publishes the commitment and opens later. The
window record is assembled by the boundary from the declared part and call entries it computes from the ticket
(`windowOf`); its header omits the salt, so its digest is not the deployed record's. An opening's `after` is bound by
nothing in `check`.

# Reference

## Reader's map

A run commits salted matrix products in 64 × 64 tiles. The verifier draws a few tiles by their credited work, recomputes
them, and publishes a number of multiply-accumulates (MACs). What does the number stand for?

* `Relation.lean`: a good tile (`GoodCell`), what the commitments stand for (`Committed`), what checking a tile hashes
  (`tileHashed`, over a tile's three `Side`s), an explicit collision (`Break`), the claim on the number (`CreditClaim`) and
  the assumption on cost (`CostAssumption`).
* `Verifier.lean`: the deployed `check`, no logic added. The older scheme H1 isn't served and isn't here.
* `Runs.lean`: the lists run Pearl+ as rounds, not by calling `check`; an accepted run of theirs is one `check` accepts.
* `Published.lean`: the bound on the published number with no `Committed`, from one prover's answers to every sample.
* `Tied.lean`: a window record W at version 2 makes each fixed operand one (`OneOperand`).
* `Sound.lean`, on `Sound/Tile.lean` (one tile, and that its rows bind: `side_bind`), `Sound/Epsilon.lean` (the published
  ε), `Sound/Fill.lean` (the credit) and `Sound/Placed.lean` (no call in two records).
* `Extract.lean`: the values behind a run's own openings (`workloadOf`, `traceOf`), and `accept_good` without `Committed`.
* `Complete.lean`: when an honest run is accepted. That one is, a one-tile run, is the deployed kernel check
  `Properties.Pouw.PearlPlus.acceptMeans_drawn` (`Witnesses.lean`), not re-proved here.
* `Graph.lean`: the algorithm as Core's graph `Rounds.pouw`, the deployed `check` its test (`pearl`), and an accepted run
  of it against any prover as its five messages in order (`pearl_accepted`). The only file that reads Core's rounds.
* `Tiles.lean`: one prover's accepted runs with one ticket (`TicketFirst`), and the bound on the published number for
  any such set of runs (`sound_credit_of_ticketFirst`).
* `Caught.lean`: the tiles that are not good hold at most the published ε of the tickets (`ticketShare_answers`).
* `Strategy.lean`: one prover across the challenges (`Strategy`), that its runs at one salt share the ticket
  (`Strategy.ticketFirst`), the good tiles (`Strategy.good`) and `sound`.
* `Coins.lean`: the coins of a first challenge, their commitment and the salt coin's opening.
* `Prove.lean`, `Prove/`: the honest prover, and its credited run through the graph (`Prove.played`).
* `Salt.lean` (a root of its own, not imported here): the first challenge is the salt coin's randomness, and an accepted
  run's salt is a function of it and the fixed operands' root (`AcceptedRun.salt_tied`, `sound_tied`).
* `Sample.lean` (a root of its own): the second challenge, `SampleWithin` and `sound_of_sampleWithin`.
* `General.lean` (a root of its own): every prover of Core's execution (`Rounds.Execution.Strategy`) is a Pearl+
  `Strategy` on `pearl` (`Strategy.ofGeneral`, `runs_of_general`), and `sound_play`, the bound for all of them.
* `Declared.lean`, `Weights.lean`: what the deployed `tieOf` accepts of a version-2 record (`tieOf_holds`), and that a
  one-pass, one-operand run's operand is the one its declaration registers (`declared_operand`, `Declares.unique`).
* `Passes.lean`: the operands a declaration registers (`declaredRoots`), that `load` holds each pass to the operands
  its calls read (`load_stated`), and every retained pass's salt as `declaredSalt` (`AcceptedRun.salt_declared`).
* `Numbers.lean` (a root of its own): the deployed ε at 1, 3, 44 and 90 samples, by kernel evaluation; `sound_play_tenth`
  (`General.lean`) is the joint bound at 44 samples with the number substituted.
* `Ordered.lean` (a root of its own): in a log of `play`, the ticket's turn is the prover's first and the openings' its
  second (`turns_of_indexed`).
* `Example.lean`: the test instance under the check, by evaluation, and `sound_credit_of_ticketFirst`'s hypotheses met
  together.

Headlines:

* `remote_checked`, `onsite_checked`: a run remote's or on site's spec accepts holds, at error 0, a plan and openings `check`
  accepts, and its statement publishes `check`'s own credit. Every theorem below from `check`'s accept is so about that run.
* `remote_good`, `onsite_good`: `opened_good` for that run, with no hypothesis left where its W states version 2.
* `published_runs`: **the headline for the lists.** Over a uniform sample, an accepted run of either list publishes more than
  `1 − 1/400` of its good tiles' MACs with probability at most `DELTA` (1/100), or two answers of the one prover collide
  (`Rewound`), where its W states version 2 or its operands are one each. It takes no `Committed` and no cost assumption. `remote_draws`, `onsite_draws`: an accepted run is one it
  speaks of, at the sample its coin's SHA-512 streams number, or carries no ticket. `published_answers`: the same of `check`.
* `accept_checks`: accept gives every requested tile opened, and passed or found over its inert-work bound.
* `accept_good`: each of them that carries a ticket is good, or over the bound, or `Break` names a collision.
* `opened_good`: the same with no `Committed`, at the values the prover's own openings show: good, or over the bound, or
  two of the prover's openings collide (`SelfBreak`). It pins only the requested tiles: every other position of the extracted
  trace is zero, so it says nothing of unopened work.
* `committed_or_unbound`: `Committed` holds for one accepted opening of every tile, or two of those collide. They are
  chosen, not sent, so the second case is evidence of nothing: it is what `Committed` adds, binding.
* `drawn_of_accept`: an accepted run's sample is the tickets its key's SHA-512 streams number.
* `published_good`: over a uniform sample, the number exceeds `1 − 1/400` of the good tiles' MACs with probability at
  most the code's `DELTA` (1/100). **No assumption on cost.** `published_good_coins`: the same over uniform bytes of the
  run's streams (`coinStreams`), from `coinBytesGiveUniformTickets`.
* `published_cost`: it exceeds what the prover spent, in dense FP8 MACs, with probability at most `DELTA + δPearlC q N`,
  that is `1/100 + (q + N)/2^128`, `N` the workload's matrix products. **Conditional on an assumption reported refuted.**
  The gap is 0: the number counts MACs, and the credit the assumption gives a tile, `1 − 1/400` of it included, is at
  least its MACs. `published_cost_coins`: the same over uniform bytes of the run's streams.
* `accept_of_tiles`: a planned run whose requested tiles all pass, or are over their bound where the run's rule leaves such
  tiles uncredited, is accepted.
* `sound`: **the headline for Core's graph.** For every `Strategy`, declaration and salt, the sample uniform: the good
  tiles are a set fixed before the sample (`Strategy.good`), and an accepted run of `pearl` on a served instance leaves
  the tiles that are not good more than `epsilon` of the tickets, at that run's count of samples over the bound, with
  probability at most `DELTA`, or two of the strategy's openings collide (`Rewound`). It takes `OneOperand`, which a
  window record at version 2 in the declaration gives (`AcceptedRun.oneOperand`), and no premise on the ticket. It holds
  at each salt; how the ticket varies with the salt does not enter.
* `sound_play`: **the statement for Core.** For every general strategy, declaration and first challenge: over a
  uniform second challenge, Core's `play` of the strategy's own answers accepts and leaves the tiles that are not good
  at the challenge's salt more than `epsilon` of the tickets with probability at most `DELTA`, or `Rewound`, or
  `CoinCollision`; at `DELTA + η`, `η` the sample's distance from uniform (`SampleWithin`).
* `play_opened`: **one execution.** An accepted `play` of any strategy's answers is a run whose every asked tile was
  opened and satisfies `TileEquation`, the deployed tile check's meaning written out. No probability.
* `sound_play_joint`: the bound over both challenges drawn as the protocol draws them, the first uniform on 224 bytes:
  an accepted run with more than `epsilon` of the tickets on tiles not good, no `Rewound`, and the run's own premises
  (`OneOperand`, tickets, `SampleWithin` at `η`) has probability at most `DELTA + η`.
* `sound_tied`: `sound` with the salt `Coins.saltAt` of the first challenge and the passes' fixed operands' root, or a
  collision among the messages hashed in checking the salt coin's openings (`CoinCollision`).
* `sound_of_sampleWithin`: `sound` over a uniform second challenge of `L` bytes, at `DELTA + η`.
* `salt_of_declaration`: two accepted runs at one first challenge whose declarations hold the same version-2 record,
  each of one pass committing one fixed operand (`OneOperandPass`), have the same salt, or `CoinCollision`: the salt is a
  function of the declaration and the first challenge. From `weightsRoot_of_declaration`, which reads the deployed
  `tieOf` and `load` (`Declared.lean`, `Weights.lean`).
* `sound_credit`: the scalar summary of `sound`, the bound on the published number (`CreditClaim`).

What each headline for the graph rests on, by kind:

* no assumption, of every prover and every transcript: `pearl_accepted`, `AcceptedRun.salt_tied`'s and `sound`'s
  statements as disjunctions;
* an exhibited collision, a disjunct and not an assumption: `Rewound` (two of the strategy's openings) in `sound`, and
  `CoinCollision` (the salt coin's openings) in `salt_tied` and `sound_tied`;
* an idealized primitive, as an error term: `η` of `SampleWithin`, in `sound_of_sampleWithin`, `sound_play` and
  `sound_play_joint`, whose bound is `DELTA + η`; `η = 0` is the ideal stream, `η = 1` always holds, and nothing here
  bounds it. `sound` and `sound_tied` are over uniform tickets and hold no hash stream;
* a conjecture on the cost of computations: none is stated here;
* a restriction on the prover's computation: none. `sound` is for every `Strategy`.

Two forms of the bound. `published_good` takes a trace τ behind the roots as given (`Committed`). `published_answers` needs
none: the run's commitment is sent before the sample's coin is flipped (`RunSpec.afterOrder`: `RUN` at place 1,
`SAMPLE_FLIP` at 2), so the passes are fixed, and one prover's answers to every sample show τ, or two of them collide. That
collision is found by rewinding the prover, whose cost is not counted here.

A tile with an excluded or voluntary fixed-operand row has no credited column (`UnitRecord.credited`'s 64-wide band), so no
ticket: the sample never draws it, and the bridge loses nothing by it.

Imported from the deployed tree: the verifier (`PouwVerifier.PearlPlus`); what its accept means (`Properties.Pouw.PearlPlus`:
`acceptMeans`, `tileAcceptMeans`, `planMeans`, `openingBinds`, `workIsTheCredit`, `drawIsOnItsStreams`); the tile's bridge to
the game (`Pouw.PearlPlus`: `tilePassGivesTheWords`, `tilePassGivesTheInertBound`, `tilePassGivesTheDecl`); the game and
TT_OUT (`Pouw.PearlC`); the binomial tail (`PousGraded.binTail`); the greedy fill and the tickets' lcm (`sum_le_fill`,
`tileTickets_real`). `acceptGivesTheAudit` isn't used: it takes as hypotheses (`DrawnOn`) what `tile_good` proves, and
doesn't tie the game's count of tiles over the bound to the verifier's.

## Assumptions

| Name | Taken by | Status |
|---|---|---|
| `epsilon` is a miss bound; the fill takes off the worst case | `published_*` | proved (`epsilon_missBound`, `credited_le`) |
| an opening is the committed values, or a collision | `accept_good` | proved (`opening_binds`) |
| every fixed-operand row of a ticketed tile passes the rules | `accept_good`, `opened_good` | proved (`fixed_ok`) |
| 64 × 64 tiles, no call in two records (`RunLayout`) | `accept_good`, `opened_good` | proved for a planned, served run (`served_tiles`, `indicesPlaced`) |
| no collision (`¬ Break`) | `Ran`, so `published_*` | conditional: SHA-512 |
| `Committed`: the values behind the roots | `accept_good`, `published_*` | conditional; not needed for one run's requested tiles (`opened_good`) |
| `OneOperand`: one root and one `n` per fixed operand | `opened_good`, `committed_or_unbound`, `sound` | proved for a run tied to a W at version 2 (`oneOperand_of_tie`; for the graph `AcceptedRun.oneOperand`, of the record the boundary assembles), so for the lists' runs with one; else conditional, on the public manifests |
| binding before the coins: the gap between `opened_good` and `published_good` | `published_good`, `published_cost`, as `Committed` | a break is an explicit witness in `published_answers`, `published_runs` (`Rewound`); else only `committed_or_unbound`: `Committed`, or an explicit collision of chosen openings |
| the passes are one across the samples | `published_answers`, `published_runs` | for the lists, by the run's order: `RUN` before `SAMPLE_FLIP`; that it makes the decoded passes equal is not a theorem. For the graph, proved from one ticket (`TicketFirst.passes`) |
| `TicketFirst`: one prover's ticket is one across the samples | `sound_credit_of_ticketFirst` | proved of a `Strategy`'s runs at one declaration and salt (`Strategy.ticketFirst`), so `sound` takes none |
| the log numbers the prover's turns as the interpreter does | `runs_of_general` | proved of `play` (`turns_of_indexed`, `Ordered.lean`, from Core's `play_indexed`); `Played` alone holds a turn's index to nothing |
| the salt is the first challenge's | `sound_tied` | proved (`AcceptedRun.salt_tied`), but for a collision in the coin tree (`CoinCollision`); that the fixed operands' root is the declaration's is proved for any number of passes, but for `SaltCollision` and `FoldCollision` (`AcceptedRun.salt_declared`) |
| `SampleWithin`: a uniform source's key numbers a sample within `η` of uniform | `sound_of_sampleWithin`, `sound_play`, `sound_play_joint` | an error term, not a premise that fails: `η = 1` always holds (`sampleWithin_one`), `η = 0` is the ideal stream, exact of no concrete hash; nothing here bounds `η`. Uniform stream bytes to tickets is proved (`coinBytesGiveUniformTickets`) |
| the run's SHA-512 streams number a uniform sample (`coinStreams`) | `published_*_coins`; `published_runs`, `published_answers` over the sample | conditional: the model, and the only step from the run to it |
| `CostAssumption`: TT_OUT(1/400) per tile, rev1 | `published_cost` | conditional, **reported refuted** |
| `AdmissibleForms`: admissible words never overflow | an honest prover, for `accept_of_tiles` | open |
| `HonestRunAccepted`: an honest run of any servable workload is accepted, its openings honest | `honest_committed` | open; needs `AdmissibleForms` |

Why `published_good` keeps `Committed`: its trace is fixed before the sample, and every tile a sample may ask for needs a
value behind it. An extraction from one run's openings depends on its sample, so it serves `opened_good`, one run, and not the
probability. An honest prover's openings give `Committed`, with themselves as the reference (`committed_honest`). That an
accepted run with `Committed` exists is `honest_committed`, from the open `HonestRunAccepted`: the deployed witness
(`testRun`) has openings but no workload or trace.

## Which hypotheses are met, and by whom

* `published_answers`: **not checked here.** The deployed `acceptMeans_honest` (`Witnesses.lean`) is an accepted run of the
  deployed scheme's honest pass, one fixed operand, at **no samples**; its file needs more than 15 GB to build, so no theorem here
  reads it. No kernel-checked run of the deployed scheme draws a tile: `check` derives its noise at k = 1,024, past what the
  kernel reaches. The one that draws a tile (`acceptMeans_drawn`) is a test instance's, which credits nothing.
* `remote_good`, `onsite_good`, `published_runs`: **no witness yet** of an accepted run of the rounds. By `checked_of_held` it needs
  all `HonestRunAccepted` does, `AdmissibleForms` first, and beyond it the direction not proved, `check`'s accept to
  the rounds': a W at version 2 its tie accepts, live coin sessions whose record reads back, and a true claim and statement.
* `published_good`, `accept_good`: `Committed` with an accepted run is `honest_committed`, from the open `HonestRunAccepted`.
* `published_cost`: not known to be met. `CostAssumption` is reported refuted (`security/lean-audit.json`, a rating). The checked
  refutations (`not_ttOutPearlCDevRev1W1_old` in `Proofs/Pouw/PearlC/TTOutW1Item1.lean`) are of W1's form on the old domain, not
  of this statement.

## Superseded variants, no package here

| Check | Run by which configuration | Superseded by | Deployed theorem |
|---|---|---|---|
| H1's credit period, `PouwVerifier.Period.protocol` (`verity/pouw/period/v1`) | none: only the development composite `verity/remote/v0` holds it, which no configuration runs; onsite's older one refuses it | Pearl+ (`verity/pouw/pearl-plus/v1`) | `h1CheckedCreditMonitoringPeriod`, the one PoUW guarantee the lock lists as deployed, on 12 open premises |
| H1's execution phase, `PouwVerifier.protocol` (`verity/pouw/v1`) | none | Pearl+, run by its rounds | `Properties.Pouw.Check.acceptMeans` and its neighbours, of the code's accept |
| the window package, `PouwWindow` | no protocol of its own: H1's checks read it, and Pearl+'s rounds take its coin labels (`SALT`, `DRAW`) and epoch rule | as the execution phase's record, Pearl+'s W tie (`tieOf`) | properties in `Properties/Pouw.lean`, no guarantee |
| the commitment package, `PouwCommit` | not a check: Pearl+ and H1 both call it | not superseded | `Properties.Pouw.Commit`, of its functions |

## The challenges

**The first challenge is the salt coin.** `Boundary.bytes` reads the first message as the verifier's 224 uniform bytes
for epoch 0's salt coin and its hiding bytes, the first half of what the deployed in-process challenger reads
(`verifier/coins.py:140`), and derives the coin commitment the check reads, the sampling coin's leaf from zero bytes
(`Coins.ofChallenge?`, `Coins.commitment`; `Coins.lean`, the one definition the honest prover uses too). The prover,
holding the challenge, forms the salt coin's opening its manifests carry (`Coins.opening`, accepted by `coinReason`:
`Coins.opens`). **This changes the protocol's boundary: the challenge reveals the salt coin**, where the deployed
challenger publishes the commitment and opens the salt coin later. The check and the bytes a prover sends are the
deployed ones. No Pearl+ run opens the sampling coin: with no coin record held and no verdict of record, the sample's
source is the input's (`Check.lean:140`), its key `drawKey` of that source (`Check.lean:149`), and `PouwCommit.drawCoin`
is not called. So `sound` is about accepted runs that are not of record; what the deployed check adds for a verdict of
record is not modelled.

**The salt is tied** (`AcceptedRun.salt_tied`). `load` requires the manifest's salt to be `epochSalt` of an opening
against the commitment after the pass's fixed operands' root (`Load.lean:283`; `load_salt`), and a commitment opens to one
salt coin but for a collision (`coinBinding`). So every pass's salt is `Coins.saltAt` of the challenge and the pass's
fixed operands' root, and the passes share it (`Check.lean:162`).

**The second challenge is the sample's source**, independent of the first: Core's two challenges suffice. `sound` is
over uniform tickets; `SampleWithin` is the distance `η` of a uniform source's sample from them, and
`sound_of_sampleWithin` its use.

What no check establishes:

* **The opening's `after` is bound by nothing.** `coinReason` compares `o.after` with the root the same manifest states
  (`PouwCommit/Coins.lean:99`), and the coin's leaf is of the coin and its hiding bytes alone (`leafValue`,
  `PouwCommit/Coins.lean:42`). For a live session the order is the ledger's signed open (`liveSaltReason`), which the
  command line runs and `check` does not.
* **With no window record at version 2 the prover picks the salt.** The fixed operands' root is the manifest's
  (`Load.lean:248`, `Load.lean:279`), stated after the challenge, and a version-1 record ties no fixed operand
  (`Tie.lean:168`, `tieEntries` with `weights := false`). `sound_tied` then holds at a salt the prover chose among as many
  as it can commit operands.
* **A window record at version 2 cannot precede the salt as a whole**, so the boundary assembles it (`windowOf`).
  `tieOf` requires W to register, for every call, entries whose `domain` hashes the salt and whose `root` is the
  ticket's (`Tie.lean:140`, `Tie.lean:141`); only its header and its `pearl-b/` entries are free of the salt. The
  declaration carries those, and the boundary computes the calls' entries with the deployed `tieEntries` from the
  ticket's manifests. Nothing the ticket sends is read as an entry: `tieOf` cannot tell who supplied one, and a record
  joined from the ticket's entries accepts a fixed operand first stated after the salt. **This changes the protocol's
  boundary**: the deployed record's header also holds the salt, so it cannot be declared before the challenge; this
  one omits it, and its digest is not the deployed record's. A fixed operand's root includes its rows' hiding bytes, so
  the operand is committed once, at the declaration, and the ticket reuses that commitment. `tieOf` ignores, and does not
  refuse, a registered value of any other prefix (`Tie.lean:162`). An honest run with its record declared is accepted
  through the graph with positive credit, by the compiled `pearl-prove` (`Prove.played`).
* **The fixed operands' root is the declaration's, for every retained pass** (`AcceptedRun.salt_declared`; for one
  pass with no collision entering, `weightsRoot_of_declaration_operands`). A pass's root folds the operands its own
  calls read (`Load.lean:277`, `load_stated`) in the operands' order (`weightsRoot_perm`). `tieOf` holds only the union
  of the passes' operands to W's `pearl-b/` entries (`Tie.lean:170`), and the passes share the salt (`Check.lean:162`),
  each keyed by its own root: so two passes with different roots exhibit `SaltCollision`, two with one root and
  different operands `FoldCollision`, and otherwise every pass reads all of W's operands.

## What the prover chooses

* **Before the salt, by the declaration**: with a window record at version 2, every fixed operand (its root and rows);
  the rounds, the dropped rounds and the window's class. With none, no operand. The number of samples and the test flag
  are the check's parameters (`Params`), declared by no message.
* **With the ticket, after the salt**: which passes it retains; each call's shape and fixed operand; each record (real
  rows, kept width, the rows declared excluded, the rows given up), so the tiles' tickets; every activation row, tied to
  no earlier value and to no other call's output; the words' root and each call's y root; every leaf's hiding salt. With
  no window record at version 2, the fixed operands and, through their root, the salt.
* **By the openings, on the sampled tiles alone**: the opened rows are the committed ones, the words are the salted
  product's, credited rows pass the per-row rules and excluded rows fail them, the inert work is within its bound or the
  tile is credited nothing, and y is the words' unscale.

The check compares no two activation rows or calls: repeated and low-rank activations are admitted. An activation row's
noise is seeded by the row's own digest, so a prover may pick rows for their noise; the check charges that only through
the inert-work bound.

## For Core

`sound` is about the values behind the ticket, not the prover's computation: it supplies no hypothesis of
`Verity.Compute.accounting` or `accounting_of_matches`. Reading the tiles' equations as jointly hard computations, and
the values behind the ticket as values of the prover's computation, is Core's layer and is not stated here.

What Core's language lacks for Pearl+:

* the declaration delivered to the prover: `Rounds.pouw` delivers it to the verifier's turns only, so a prover of
  Core's execution (`Rounds.Execution.Strategy`, which fixes each reply by what was delivered before it) depends on the
  declaration only by being fixed together with it;
* a coin committed before a message and opened after it: the deployed salt is the opening of the epoch's coin commitment
  at the fixed operands' root. `Boundary.bytes` instead reads the challenge as the coins themselves, so the prover holds
  the salt coin before it states the fixed operands' root;
* a challenge that is not uniform bits: the sample is tickets drawn by SHA-512 streams of the source's key
  (`SampleWithin`);
* a result beside the verdict bit: the check publishes a number and ε, and `Rounds.pouw`'s test returns one bit;
* positions fixed by the prover: `Rounds.computeAccounting` takes the positions with the sampling table, before the run,
  and Pearl+'s tiles and tickets are the ticket's;
* a turn in a numbered scope (`Rounds.Execution.played_step`), and a message as framed bytes (`bytes?`, `frames?`).

What looks wrong in the executable (recorded, not fixed):

* The lists run `check`'s parts as rounds (`Core.Remote.V1.workOf`), not `check`. `Runs.lean` proves the one direction
  soundness needs; that a run `check` accepts can be played as an accepted run of the rounds is not stated.
* `PouwSound` (`Properties/Verity/Game.lean`, `Holds`) claims `(1 − ρ)(1 − ε)·macs`. The sample is by tickets and the check
  subtracts the worst case in MACs, so its published number can be lower than that claim.
* `runCommitment` leaves out the `A` roots, and the command line's `--tie` to the window record is optional.
* The challenger's signatures are checked in the command line, after `check`, not by it.
* `tools/verity/configurations/remote_list.toml` sets `samples = 3`: at δ = 1/100 the published ε is about 78.5%.
* The bridge's theorems (`acceptGivesTheAudit`) are in neither guarantee lock.
* **`OneOperand` holds only of a W at version 2.** `check` takes the W tie as optional; the lists' run always has it
  (`Protocol.inputOf`), and a W that states version 2 forces `OneOperand`. A W that states no version is taken as version 1:
  `tieOf` skips the fixed operands, `plan` compares no `weightRoots` across passes, and the run publishes no sign of it
  (`RunSpec.outputs` drops the tie's `weights`). Refusing version 1 in `RunSpec.planOf` would remove the hypothesis.
-/
