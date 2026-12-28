import constructions.Spot.Protocol
import constructions.Spot.Design
import constructions.Spot.Reference
import constructions.Spot.Sound
import constructions.Spot.Circuit
import constructions.Spot.Core
import constructions.Spot.Instance
import constructions.Spot.Honest
import constructions.Spot.Calls

/-! # SPOT over a sequence of stages

One function and one theorem for every number of stages, in namespace `Spot`. A proposal for Core
to adopt, not a second SPOT.

## (i) What is fixed before what

A stage is the verifier's challenge, then the prover's reply. `spot witness stages select capacity
argument` (`Protocol.lean`) recurses on the stages: none left, the base argument (any
`Fin capacity → Interaction`) runs on the requests `select` reads from the messages so far. The
declaration is fixed before the first challenge, and each reply given the challenges so far. After
each challenge the prover can still choose its later replies and its base sessions.

For a circuit (`Circuit.lean`): `Blocks` gives every block its gates and its parent, a block of depth
k being sampled by challenge k+1; `table h` holds the entries the reply after the challenges h commits.
The reference trace of a depth-k block (`io`) is its parent's on the parent's boundary and the tables'
elsewhere, so it reads the first k challenges; `bad h b`: b is not locally correct at that trace.

## (ii) What acceptance establishes

* `stage_calls` (`Calls.lean`). ONE execution, no assumption. An accepted replay of `spot` over any
  stages calls the base argument on exactly `select (d :: ms)`, on the rest of the transcript.
* `forced`. ONE execution, no assumption. A selected incorrect block has an incorrect child: Core's
  `refinement_iff`, once for each depth.
* `explained`. ONE execution, any prover. On a run that reads no entry two ways and departs from no
  reference, each witness extracted for a selected block reads its ports as the block's trace does.
* `Coverage`, `Coverage.cons`, `coverage_core`. COUNT over the sequences of challenges, a property
  of the design: from a harmful start at most n end in a selection with no incorrect block; it
  composes by a sum over the stages; Core's `Coverage` is its value at two.
* `sound_circuit`. COUNT over the runs: every sequence of challenges under every trial (the base
  coins of every session, an extractor's seed). `x` is whatever the base argument's extractor
  returns for each run and block: a witness of Core's `CircuitStatement` that holds, or none. Either
  the blocks incorrect at the declaration's reference trace are not harmful, or
  accepted runs ≤ n·trials + lost + twofold + β; and the runs accepted with a selected block
  unexplained ≤ lost + twofold + β. Each term once for all the stages: n·trials is 1 − coverage
  (`sound_rate`: as a rate of the runs); lost (accepted, selection or extraction failed) is the base
  argument's knowledge count, the caller's to bound; twofold (the run's own witnesses read one
  entry two ways) and β (runs that depart from a reference; β² ≤ entries × ordered pairs of runs
  that exhibit two values for one entry) are collisions, an explicit break the theorem returns. No
  binding is assumed. A reference is any that few runs depart from (`Few`); the value the fewest
  depart from is one (`reference_few`, no assumption), and it reads no later challenge.
  Hypotheses: `Coverage`, and three checks on the layout that say nothing of the prover.
  `Refined`: each block selected before the last stage is the disjoint union of its children.
  `Ported`: each gate on the boundary of a selected block is in a port of its statement.
  `Tables`: a gate lies in one committed entry, and a port committed after i challenges holds no
  gate on the boundary of an ancestor above depth i.
  `Instance.lean` (`Tree`): at a layout of three depths all four hold together, coverage 1/8.
  `sound` (`Sound.lean`) is the same count for abstract `bad`, with `forced` and `explains` as
  hypotheses. Any prover: `accepted` and `x` are any functions of the run.
* `Honest.lean`, `Instance.lean`: the honest prover as a function of what it has seen, accepted
  by evaluation; verdicts by evaluation at no stage and at one, two and three.

## (iii) For Core

Core's statements for two challenges, word for word, are values (`Core.lean`, `Calls.lean`):
`Sampled.two_stage_extracted` and `Sampled.two_stage_sound` (`two_stage_extracted`,
`two_stage_sound`), `Rounds.Normalize.spot_calls` (`spot_calls`), `Rounds.spot` (`spot_core`, `rfl`).

* `verity/protocols/proof/SPOT.lean`: `checkStatements` becomes `check`, `spot` takes the stages
  and `select`. `Sampling.lean`, `Definitions/Protocols/SPOT.lean`: `Design`, `Forced`, `Coverage`
  replace `SamplingDesign` and `Coverage`; `Table` builds a `Design` (`ofCore`).
* `Proofs/Protocols/SPOT/Extracted.lean`: `Extracted`, `Tables`, `Ported`, `Explained` take blocks
  and tables of any depth; the proofs of `two_stage_binding`, `departures_total`,
  `two_stage_argument` and `two_stage_extracted` go. `Proofs/Protocols/SPOT.lean` keeps
  `refinement_iff`; `Coverage.two_stage` stays while `SPOTSoundness.lean`'s `Coverage.sound`
  (binding assumed) reads it: that one is not derived here.
* `SPOTExecution.lean`: `mapped` becomes public (`Calls.lean` reads it by its private name: this
  package has no Batteries); `invoked`, `stages`, `spot_calls` are `invoked`, `staged`, `stage_calls`.
* The leaf (Flock's session as the base `argument`) supplies, for each run: `accepted`; `Extracted`
  (each selected block's ports, a function of the challenges, and a witness that holds or none);
  the tables with `Tables` and `Ported`; and its knowledge count as the bound on lost, through
  `stage_calls`. `value` is derived from the witnesses, not supplied. -/
