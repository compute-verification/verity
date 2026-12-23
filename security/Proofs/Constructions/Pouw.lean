import Proofs.Constructions.Pouw.Relation
import Proofs.Constructions.Pouw.Verifier
import Proofs.Constructions.Pouw.Sound
import Proofs.Constructions.Pouw.Extract
import Proofs.Constructions.Pouw.Complete
import Proofs.Constructions.Pouw.Tied
import Proofs.Constructions.Pouw.Adapter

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
  A build target of its own, not imported here: with it, `Constructions.lean` maps more files than Linux lets a process
  by default (`vm.max_map_count`, 65,530).
* `Tied.lean`: a window record W at version 2 makes each fixed operand one (`OneOperand`).
* `Sound.lean`, on `Sound/Tile.lean` (one tile, and that its rows bind: `side_bind`), `Sound/Epsilon.lean` (the published
  ε), `Sound/Fill.lean` (the credit) and `Sound/Placed.lean` (no call in two records).
* `Extract.lean`: the values behind a run's own openings (`workloadOf`, `traceOf`), and `accept_good` without `Committed`.
* `Complete.lean`: when an honest run is accepted. That one is, a one-tile run, is the deployed kernel check
  `Properties.Pouw.PearlPlus.acceptMeans_drawn` (`Witnesses.lean`), not re-proved here.
* `Adapter.lean`: the only file that reads Core.

Headlines:

* `remote_checked`, `onsite_checked` (`Runs.lean`): a run remote's or on site's spec accepts holds, at error 0, a plan and openings `check`
  accepts, and its statement publishes `check`'s own credit. Every theorem below from `check`'s accept is so about that run.
* `remote_good`, `onsite_good` (`Runs.lean`): `opened_good` for that run, with no hypothesis left where its W states version 2.
* `accept_checks`: accept gives every requested tile opened, and passed or found over its inert-work bound.
* `accept_good`: each of them that carries a ticket is good, or over the bound, or `Break` names a collision.
* `opened_good`: the same with no `Committed`, at the values the prover's own openings show: good, or over the bound, or
  two of the prover's openings collide (`SelfBreak`). It pins only the requested tiles: every other position of the extracted
  trace is zero, so it says nothing of unopened work.
* `committed_or_unbound`: `Committed` holds for one accepted opening of every tile, or two of those collide. They are
  chosen, not sent, so the second case is evidence of nothing: it is what `Committed` adds, binding.
* `ran_of_accept`: an accepted run's sample is the tickets its key's SHA-512 streams number.
* `published_good`: over a uniform sample, the number exceeds `1 − 1/400` of the good tiles' MACs with probability at
  most the code's `DELTA` (1/100). **No assumption on cost.** `published_good_coins`: the same over uniform bytes of the
  run's streams (`coinStreams`), from `coinBytesGiveUniformTickets`.
* `published_cost`: it exceeds what the prover spent, in dense FP8 MACs, with probability at most `DELTA + δPearlC q N`,
  that is `1/100 + (q + N)/2^128`, `N` the workload's matrix products. **Conditional on an assumption reported refuted.**
  The gap is 0: the number counts MACs, and the credit the assumption gives a tile, `1 − 1/400` of it included, is at
  least its MACs. `published_cost_coins`: the same over uniform bytes of the run's streams.
* `accept_of_tiles`: a planned run whose requested tiles all pass, or are over their bound where the run's rule leaves such
  tiles uncredited, is accepted.
* `sound_of_run`: `opened_good` for an accepted run of Core's period with this check as an accounting child.

The published-credit theorems (`published_good`, `published_cost` and their `_coins` forms) are about a τ fixed before
the sample, `Committed`'s; what an accepted run gives with no such premise is the per-run `opened_good`. The gap between them
is binding before the coins, available only as `committed_or_unbound`'s alternative: `Committed`, or an explicit collision.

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
| binding before the coins: the gap between `opened_good` and `published_good` | `published_*`, as `Committed` | only `committed_or_unbound`: `Committed`, or an explicit collision of chosen openings |
| the run's SHA-512 streams are uniform bytes (`coinStreams`) | `published_*_coins` | conditional: the model, and the only step from the run to it |
| `CostAssumption`: TT_OUT(1/400) per tile, rev1 | `published_cost` | conditional, **reported refuted** |
| `AdmissibleForms`: admissible words never overflow | an honest prover, for `accept_of_tiles` | open |
| `HonestRunAccepted`: an honest run of any servable workload is accepted, its openings honest | `honest_committed` | open; needs `AdmissibleForms` |
| `CorePouw`, `CoreFull` | `core_accounting` | open research |

Why `published_good` keeps `Committed`: its trace is fixed before the sample, and every tile a sample may ask for needs a
value behind it. An extraction from one run's openings depends on its sample, so it serves `opened_good`, one run, and not the
probability. An honest prover's openings give `Committed`, with themselves as the reference (`committed_honest`). That an
accepted run with `Committed` exists is `honest_committed`, from the open `HonestRunAccepted`: the deployed witness
(`testRun`) has openings but no workload or trace.

## For Core

The gap to `accounting`: `core_accounting` applies it to the ticket bits, from two premises nothing deployed supplies.
`CorePouw`: from the good tiles' words to values the priced machine computed, at positions fixed across a family of runs, by
the deadline. `CoreFull`: from those bits to the machine's whole trace at a bounded cost. `published_cost` implies neither: it
bounds a cost model's total and names no circuit.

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
