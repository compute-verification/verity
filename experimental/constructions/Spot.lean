import constructions.Spot.Protocol
import constructions.Spot.Design
import constructions.Spot.Reference
import constructions.Spot.Sound
import constructions.Spot.Circuit
import constructions.Spot.Core
import constructions.Spot.Instance
import constructions.Spot.Calls

/-! # SPOT over a sequence of stages

One function and one theorem for every number of stages. Namespace `Spot` (Core's own are
`Rounds.spot` and `Verity.SPOT`). A proposal for Core to adopt, not a second SPOT.

## (i) What is fixed before what

A stage is the verifier's challenge, then the prover's reply. `spot witness stages select capacity
argument` (`Protocol.lean`) recurses on the stages: none left, the base argument runs on the requests
`select` reads from the messages so far; otherwise one stage, then the rest. The declaration is the
graph's input, fixed before the first challenge. Each challenge waits for the latest message. Each
reply reads every earlier message, so it is fixed given the challenges so far and nothing later. The
stage that closes the selection has no reply: the base argument follows it. After each challenge the
prover can still choose its later replies and its base sessions, from everything it has seen.

`spot_core`, by `rfl`: Core's `Rounds.spot` is `spot` at `[⟨first, some commit⟩, ⟨second, none⟩]`.

The base argument is an argument of `spot`, any `Fin capacity → Interaction`: `spot w ss select n flock`
and `spot w ss select n maskedFlock` are function applications, and `spot` reads neither.

## (ii) What acceptance establishes

`Design` gives the blocks selected by the challenges so far, with one type of blocks for every depth.
The prover's freedom is `bad`: the incorrect blocks at each depth, fixed by the challenges before it,
every selected incorrect block having an incorrect child (`Forced`).

* `Coverage d kid coins harmful n`. COUNT over the sequences of challenges: from a harmful start at
  most n end in a selection with no incorrect block. No assumption: a property of the design.
* `Coverage.cons`. COUNT. Coverage composes by a sum over the stages: n₁ of the first stage alone and
  n₂ of the rest after each first challenge give n₁·(runs of the rest) + (first challenges)·n₂.
* `coverage_core`. Core's `Coverage` of a `SamplingDesign` is `Coverage` at its two stages.
* `sound`. COUNT over the runs, every sequence of challenges under every trial (the base coins of
  every session, an extractor's seed). Either the start is not harmful, or
  accepted runs ≤ n·trials + (accepted runs in `exception`) + β, with β² ≤ (entries of all stages) ×
  (ordered pairs of runs that share an entry and exhibit two values for it). Terms: 1 − coverage, by
  the design; the base argument's knowledge count, which is the caller's bound on `exception` (runs
  with a selected statement and no extracted witness, at most a share κ); collisions, an explicit
  break the theorem returns as pairs of runs (and, inside `exception`, runs that read one entry two
  ways). Each term once for all the stages. No binding assumption: the reference of each entry is the
  value the fewest runs sharing it depart from, and it reads no later challenge.
  Hypotheses, each about ONE execution and still to be proved for a circuit: `Forced` for `bad`, and
  `explains`: an accepted run outside `exception` that departs from no reference has no incorrect
  block in its last selection. For Core's circuits these are `refinement_iff` chained through the
  depths and the argument of Core's `two_stage_binding`, with a table of entries for each sequence of
  challenges in place of `Tables.one` and `Tables.two`.
* Any prover: `accepted`, `value` and `bad` are any functions of the run. Nothing asks for one child
  for each pair of challenges, or for sessions independent of one another.
* `Open.lean`: `StageCalls`, ONE execution, joins `sound` to `play` of the graph.
* `Instance.lean`: runs by evaluation at no stage and at one, two and three.

## (iii) For Core

* `verity/protocols/proof/SPOT.lean`: `checkStatements` takes any number of messages (`check`);
  `spot` takes the stages and `select`; `spotStages` and the two-challenge `spot` become values.
* `Sampling.lean`, `Definitions/Protocols/SPOT.lean`: `Design`, `Forced`, `Coverage` replace
  `SamplingDesign` and `Coverage`; `Table` builds a `Design`. Core's `Coverage.two_stage`,
  `Coverage.bound` and `two_stage_argument` are `Coverage.bound` here at two stages.
* `Proofs/Protocols/SPOT/Extracted.lean`: `two_stage_binding` is `strays_collide` at the tables of
  two stages; `two_stage_extracted` and `Bounded` are `sound`; `Sound.lean`'s `two_stage_sound`
  supplies `exception` from the base argument's count, unchanged.
* `SPOTExecution.lean`: `invoked` for `check`, then `spot_calls` by induction is `StageCalls`.
* The leaf (Flock or any argument) gives, for each run and selected statement: an extracted witness
  that holds, or none; the entries its witness reads, each in the table of a sequence of challenges
  the run starts with; and the count of accepted runs with none. -/
