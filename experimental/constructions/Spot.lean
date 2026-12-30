module

public import constructions.Spot.Protocol
public import constructions.Spot.Design
public import constructions.Spot.Reference
public import constructions.Spot.Sound
public import constructions.Spot.Circuit
public import constructions.Spot.Core
public import constructions.Spot.Instance
public import constructions.Spot.Honest
public import constructions.Spot.Calls
public import constructions.Spot.Satisfiable

/-! # SPOT over a sequence of stages

One function and one theorem for every number of stages, in namespace `Constructions.Spot`.

In Core's design. Computation: none: this is a sampling layer over a base argument; the declared computation is a
`CircuitDescription` with its `eval`, a parameter. Construction: none of its own, and no y; the values are the base
argument's witnesses. Response: commitments to the blocks' boundary values, stage by stage, then the base argument on
the selected blocks. Handoff: not applicable: `Explained.correct` supplies that a selected, explained block of the
DECLARED trace is locally correct, which a construction needs beside its own `Matches`. Program form: plain Lean
functions called from the graph's rounds; none is in Core's Dataflow yet.

## (i) What the prover has to solve

A stage is the verifier's challenge, then the prover's reply. `spot witness stages select capacity argument`
(`Protocol.lean`) recurses on the stages; with none left, the base argument (any `Fin capacity → Protocol`) runs on
the requests `select` reads from the messages so far. The declaration, the graph's input, is fixed before the first
challenge, and each reply given the challenges before it; the stages, `select` and `capacity` are Lean parameters no
message carries; after each challenge the prover still chooses its later replies and its base
sessions. For a circuit (`Circuit.lean`), `Blocks` gives each block its gates and parent, a depth-k block is sampled
by challenge k+1, and `table h` lists the entries committed after the challenges `h`. In the count `table` is a free
function of `h`: that it is what the graph's replies commit is the caller's to show. The reference trace of a depth-k
block (`io`) is its parent's on the parent's boundary and the tables' elsewhere; `bad h b`: `b` is not locally correct
there. The analysis counts runs that explain every selected block when the initial set of incorrect blocks meets the caller’s condition.

## (ii) What acceptance establishes

Counted over: every sequence of challenges, one from each stage's set, under every trial (the base coins of every
session and an extractor's seed), each point once.

* `spot_core`. Core's `Rounds.spot` IS `spot` at its two stages (`coreStages`), by definition.
* `stage_calls`. ONE execution, no assumption: an accepted replay of `spot` calls the base argument on exactly
  `select (d :: ms)`, on the rest of the transcript. It joins the selection to the run, and not `table`.
* `forced`. ONE execution, no assumption: a selected incorrect block has an incorrect child (Core's
  `refinement_iff`, once for each depth).
* `explained`. ONE execution, any prover: on a run that reads no entry two ways and departs from no reference, each
  extracted witness of a selected block reads its ports as the block's trace does.
* `Coverage`, `Coverage.cons`, `coverage_core`. COUNT over the sequences of challenges, a property of the design:
  when the initial mask meets the condition at most `n` end with no incorrect block selected; it composes over the stages; Core's
  `Coverage` is its value at two.
* `headline`. COUNT, any prover (`accepted` is any event of the run, and the extractor's output `x` any function of it
  whose every witness holds, `Extracted`): either
  the blocks incorrect at the reference trace fall outside the condition, or accepted ≤ n·trials + lost + twofold + β; and the
  runs accepted with a selected block unexplained ≤ lost + twofold + β (`sound_rate`: as a share of the runs).
  Hypotheses by kind. Checks on the layout, which say nothing of the prover: `Refined` (a block selected before the
  last stage is the disjoint union of its children), `Ported` (a gate on a selected block's boundary is in a port),
  `Tables` (a gate lies in one entry, and a port committed after i challenges holds no gate on the boundary of an
  ancestor above depth i). A property of the design: `Coverage`. The caller's to bound: `lost`, the runs accepted
  with the selection or extraction failed (the base argument's knowledge count). Breaks returned, no binding
  assumed, each a `Common.Collision` of the row commitment: `twofold`, the runs on which the finder `findBreak` returns
  one, THIS run's own witnesses reading one entry two ways; `β`, the runs that depart from a reference, with `β²` ≤
  entries × the ordered pairs of runs of the same prover on which the finder `findPairBreak` returns one, the two values the
  pair exhibits for one entry. `Few`:
  the reference the fewest runs depart from has it (`reference_few`, no assumption) and reads no later challenge.
* `Marked`, `satisfiable` (`Satisfiable.lean`): the four hypotheses hold together at three stages with one incorrect
  gate, accepted on 7 of 8 runs, bound 7, tight. At `Tree` (`Instance.lean`) every gate is an input, so no block is
  incorrect (`Tree.no_initial_error`): its instances exercise the layout checks, not the bound.
* `Honest.lean`, `Instance.lean`: the honest prover, accepted by evaluation; verdicts at no stage and one to three.

Not established: that `lost` is small (the base argument's knowledge error, bounded by the caller); that `twofold`
and `β` are small (each is a collision of the commitment, bounded only under a binding assumption the caller names);
any bound when the incorrect blocks fall outside the condition.

## (iii) How Verity uses it

Flock is the base argument in `security/Proofs/Constructions/Flock/Spot/`: `spot_flock` (any stages, any prover) bounds
`lost` by Flock's knowledge count over every selected block, on a bound of that error (`knows`), the layout checks
above, and that each request is of the statement its challenges select (`Requests`, `Total`); `spot_flock_registered` is its value at Core's two
stages and a registered table of sixteen blocks of two; `spot_flock_pair` at `Tree.pair`'s three stages, two leaves
a run. Core's two-stage statements are values word for word (`two_stage_extracted`,
`two_stage_sound`, `Core.lean`; `stage_calls`, `Calls.lean`).

Parameter point: sixteen blocks of two, m = 25 (`rate_registered_25`): either no parent block is incorrect at the
reference trace, or accepted ≤ 31/32 + knowledge25 κ b + β/runs of the runs, with `twofold` zero. Primitive idealized:
finders below `κ` at each session prover. That the graph decodes the registered table and its requests (`reads` and
five more, in Flock's map) are `Prop`s still to be proved at a deployed table.

Do not conclude: a bound of one as security; soundness without bounding `β` (a collision of the row commitment); any
bound at `Tree`, where nothing is incorrect. -/

@[expose] public section
