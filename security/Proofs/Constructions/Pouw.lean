import Proofs.Constructions.Pouw.Relation
import Proofs.Constructions.Pouw.Verifier
import Proofs.Constructions.Pouw.Sound
import Proofs.Constructions.Pouw.Extract
import Proofs.Constructions.Pouw.Complete
import Proofs.Constructions.Pouw.Tied
import Proofs.Constructions.Pouw.Published
import Proofs.Constructions.Pouw.Runs
import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Forced
import Proofs.Constructions.Pouw.Caught
import Proofs.Constructions.Pouw.Strategy
import Proofs.Constructions.Pouw.Conjectures
import Proofs.Constructions.Pouw.Example

/-!
# PoUW, the served scheme Pearl+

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
* `Forced.lean`: the problems a ticket poses under a salt (`Problem`: inputs, shared values, outputs, the stage each is
  fixed at), and the scalar bound for any set of runs with one ticket (`forced_of_ticketFirst`).
* `Caught.lean`: the tiles that are not good hold at most the published ε of the tickets (`covered_answers`).
* `Strategy.lean`: one prover across the challenges (`Strategy`), that its runs at one salt share the ticket
  (`Strategy.ticketFirst`), the solved set (`Strategy.solved`) and `forced`.
* `Conjectures.lean`: what is not proved, stated: `JointHard`, `JointHardAdaptive` over what the prover chooses after the
  salt (`Choice`), and `CommitmentMaterialized`.
* `Example.lean`: an honest run of the graph, accepted by evaluation, and `forced_of_ticketFirst`'s hypotheses met together.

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
* `forced`: **the headline for Core's graph.** For every `Strategy`, declaration and salt, the sample uniform: the solved
  problems are a set fixed before the sample (`Strategy.solved`), and an accepted run of `pearl` on a served instance
  leaves the unsolved problems more than `epsilon` of the tickets, at that run's count of samples over the bound, with
  probability at most `DELTA`, or two of the strategy's openings collide (`Rewound`). It takes `OneOperand`, which a
  window record at version 2 in the declaration gives (`AcceptedRun.oneOperand`), and no premise on the ticket. It holds
  at each salt; how the ticket varies with the salt does not enter.
* `forced_credit`: the scalar summary of `forced`, the bound on the published number.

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
| `OneOperand`: one root and one `n` per fixed operand | `opened_good`, `committed_or_unbound` | proved for a run tied to a W at version 2 (`oneOperand_of_tie`), so for the lists' runs with one; else conditional, on the public manifests |
| binding before the coins: the gap between `opened_good` and `published_good` | `published_good`, `published_cost`, as `Committed` | a break is an explicit witness in `published_answers`, `published_runs` (`Rewound`); else only `committed_or_unbound`: `Committed`, or an explicit collision of chosen openings |
| the passes are one across the samples | `published_answers`, `published_runs` | for the lists, by the run's order: `RUN` before `SAMPLE_FLIP`; that it makes the decoded passes equal is not a theorem. For the graph, proved from one ticket (`TicketFirst.passes`) |
| `TicketFirst`: one prover's ticket is one across the samples | `forced_of_ticketFirst` | proved of a `Strategy`'s runs at one declaration and salt (`Strategy.ticketFirst`), so `forced` takes none |
| the log numbers the prover's turns as the interpreter does | `Strategy.runs_of_ordered` | conditional: `Played` holds a turn's index to nothing |
| the salt is the challenge's | `forced`, at `runSalt` | open: see "The salt and the sample" |
| the sample message's SHA-512 streams number a uniform sample | from the graph's sample to `forced`'s | conditional: the model (`coinStreams`) |
| `JointHard`, `CommitmentMaterialized` | no theorem | open: stated in `Conjectures.lean` |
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

## The salt and the sample

The graph's salt message is the epoch's coin commitment (`Boundary.bytes.coins`), not the coin. The coin's opening is in
the ticket's manifests. A pass's salt is the stream of the opened coin keyed by the commitment's epoch and root and the
fixed operands' root (`PouwCommit.saltOf`), once the coin opens against the commitment at the salt's label
(`PouwCommit.coinReason`, in `load`). So the salt is one for a commitment and a fixed operands' root, but for a collision
in the coin's tree, and with a window record at version 2 the fixed operands' root is the declaration's. What no check
establishes:

* that the coin was opened after the fixed operands' root: `coinReason` compares the opening's `after` field, which the
  coin's leaf does not bind, with the root the same manifest states. For a live session it is the ledger's signed open
  (`liveSaltReason`), which the command line runs and `check` does not;
* with no window record at version 2, that the fixed operands' root precedes the coin: a prover holding the coin picks
  the root, so the salt;
* in the graph, that the challenge is a commitment to a uniform coin the prover did not hold at the declaration, and a
  turn at which the coin is opened. Uniform bits decode as no commitment, so `pearl Boundary.bytes` accepts no run on a
  uniform challenge.

The sample message is the source of the sample's key (`drawKey`, on the run's commitment), whose SHA-512 streams number
the tickets (`draw`). `forced` is over uniform tickets; the step from uniform source bytes to them is the model
assumption `coinStreams`, and enters once, between the graph's sample and `forced`'s probability.

## What the prover chooses

* **Before the salt, by the declaration**: with a window record at version 2, every fixed operand (its root and rows);
  the rounds, the dropped rounds, the window's class and the number of samples. With none, no operand.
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

`forced` is about the values behind the ticket, not the prover's computation: it supplies no hypothesis of
`Verity.Compute.accounting` or `accounting_of_matches`. `CommitmentMaterialized` is the `Matches` they need, at the gates
before the ticket; `JointHard` is the lower bound a price would rest on.

What Core's language lacks for Pearl+:

* a reply fixed by what its party has read: `Answers` is one run's table, indexed by a turn counter that `Played` reads
  from the log, so nothing structural makes a reply depend only on what was delivered before it. `Strategy.ticketFirst`
  is the evidence: stated of functions of the delivered messages it is three lines, and `Strategy.runs_of_ordered` must
  take the numbering of the log as a premise to reach `Played`;
* a coin committed before a message and opened after it: the deployed salt is the opening of the epoch's coin commitment
  at the fixed operands' root, so `Boundary.bytes` reads the salt's message as that commitment, and `Action.challenge`'s
  uniform bits are not the salt itself;
* a challenge that is not uniform bits: the sample is tickets drawn by SHA-512 streams of the coin (`coinStreams`);
* a result beside the verdict bit: the check publishes a number and ε, and `Rounds.pouw`'s test returns one bit;
* positions fixed by the prover: `Rounds.computeAccounting` takes the positions with the sampling table, before the run,
  and Pearl+'s tiles and tickets are the ticket's;
* a turn in a numbered scope (`played_step`), and a message as framed bytes (`bytes?`, `frames?`).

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
