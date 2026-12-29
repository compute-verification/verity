import Proofs.Flock.Argument.Table.Game
import Proofs.Flock.Argument.Table.Extract
import Proofs.Flock.Argument.Table.Sound
import Proofs.Flock.Argument.Table.Knowledge
import Proofs.Flock.Argument.Table.Family
import Proofs.Flock.Argument.Table.Collisions
import Proofs.Flock.Argument.Table.Path
import Proofs.Flock.Argument.Table.Numbers
import Proofs.Flock.Argument.Run.Interact
import Proofs.Flock.Argument.Run.Live
import Proofs.Flock.Argument.Run.Coins
import Proofs.Flock.Argument.Run.GameCoins
import Proofs.Flock.Argument.Run.TableCoins
import Proofs.Flock.Argument.Run.Session
import Proofs.Flock.Argument.Run.Sound
import Proofs.Flock.Argument.Run.Knowledge
import Proofs.Flock.Argument.Run.Follow
import Proofs.Flock.Argument.Run.Simulate
import Proofs.Flock.Argument.Run.Decode
import Proofs.Flock.Argument.Run.Record
import Proofs.Flock.Argument.Run.AtSetting
import Proofs.Flock.Argument.Bytes
import Proofs.Flock.Argument.Statement.Executable
import Proofs.Flock.Argument.Statement.Placement
import Proofs.Flock.Argument.Statement.Setup
import Proofs.Flock.Argument.Statement.Loops
import Proofs.Flock.Argument.Statement.Parse
import Proofs.Flock.Argument.Statement.Sample
import Proofs.Flock.Argument.Statement.Rows
import Proofs.Flock.Argument.Statement.Output
import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Argument.Statement.Premises
import Proofs.Flock.Argument.Statement.Tabled
import Proofs.Flock.Argument.Statement.Shape
import Proofs.Flock.Argument.Statement.Registered
import Proofs.Flock.Argument.Complete.Reply
import Proofs.Flock.Argument.Complete.Run
import Proofs.Flock.Argument.Complete.Frames
import Proofs.Flock.Argument.Complete.Outer
import Proofs.Flock.Argument.Complete.Honest
import Proofs.Flock.Argument.Complete.Decision
import Proofs.Flock.Argument.Complete.Reps
import Proofs.Flock.Argument.Complete.Kernel
import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Argument.Complete.Session
import Proofs.Flock.Argument.Complete.Rounds
import Proofs.Flock.Argument.Complete.Checks
import Proofs.Flock.Argument.Complete.Text
import Proofs.Flock.Argument.Complete.Sample
import Proofs.Flock.Argument.Complete.Decodes
import Proofs.Flock.Argument.Complete.Replay
import Proofs.Flock.Argument.Complete.Assembly
import Proofs.Flock.Argument.Complete.Conditions
import Proofs.Flock.Argument.Complete.Setting
import Proofs.Flock.Argument.Headline
import Proofs.Flock.Argument.Numbers
import Proofs.Flock.Argument.Spot.Sixteen
import Proofs.Flock.Argument.Masked.Table
import Proofs.Flock.Argument.Masked.Headline
import Proofs.Flock.Argument.Masked.TableCoins
import Proofs.Flock.Argument.Masked.Collisions
import Proofs.Flock.Argument.Masked.Complete
import Proofs.Flock.Argument.Masked.Counts
import Proofs.Flock.Argument.Masked.LiveCoins
import Proofs.Flock.Argument.Masked.Rep
import Proofs.Flock.Argument.Masked.Session
import Proofs.Flock.Argument.Masked.Accepts
import Proofs.Flock.Argument.Masked.Zk
import Proofs.Flock.Argument.Masked.Prover
import Proofs.Flock.Argument.Masked.Reading
import Proofs.Flock.Argument.Masked.Law
import Proofs.Flock.Argument.Masked.Point

/-!
# Flock on Core's execution

Flock is an interactive argument for one statement of the executable verifier: a circuit table and its ports. This is
its entry. Masked Flock's is `Masked/PlayZk.lean`; SPOT over Flock's is `Spot/Leaves.lean`.

## What is fixed, and what the prover chooses

* Fixed before any coin: the setting `s` (`Session.setting p sample bound = .ok s`: the profile's files, the sample,
  the frame length). Setup fixes from it the statement `t`, the session's turns and its graph `graphWith Plain.ops s`.
* The prover is fixed too: any `Rounds.Execution.Strategy σ`, a function from the sequence of everything delivered to
  its turns so far to its next message or a refusal. It reads no later coin.
* The verifier's first message `first` (the coin tree's root and key) is a parameter of every statement. Its live coins
  `ω : Live s` are uniform, one draw an execution.
* After each challenge the prover still chooses its later messages. The level-0 root is sent before the link points, and
  each round's bytes before that round's coins.

One execution is `playAt s first σ ω`: Core's `Rounds.Execution.play` of the graph. It is accepted when it returns the
verdict one.

## What acceptance establishes

Each statement is a probability over executions, for any prover, and takes `PlainTags` and one table (`count ≤ 1`),
read off the profile: no assumption. `τ` is the strategy of the table game (`Table/Game.lean`) that `σ` gives.

* **Soundness**, `sound_of_setting_play` (`Play.lean`), over `ω`: on a statement with no witness the execution is
  accepted with probability at most `soundError H512 enc512 leaf512 τ` = `epsMinus τ + √(2^logLen₀·2q₀·adv₀L τ)`.
  Hypothesis: `Claims.Json.Good s.sample`, decidable: no assumption.
* **Knowledge soundness**, `knowledge_sound_of_setting_play` (`Play.lean`), over `ω` and the coins of `K ≥ 1` reruns:
  the extractor reruns `play`, reads each execution's log, and an execution is accepted while it returns no witness with
  probability at most `knowledgeError … τ K` = `epsMinus τ + (K·adv₀L τ + 2^logLen₀/(e·K))`. Hypotheses: `Good`;
  `PlanAgrees`, decidable, evaluated in the kernel at one size (`planAgrees_25_22_8`) and the caller's to check
  elsewhere.
* **The error's terms.** `epsMinus τ` is the oracle error `tableError` (at most `2^-205` at the deployed schedule,
  `tableError_le`), a square-root term for each repetition and level at the probability that two runs open a position
  differently, and the probability that one run opens a position twice differently. `adv₀L τ` is the probability that
  two runs open a level-0 position differently. Each prover term is at most the probability that a named finder outputs
  a SHA-512 collision (`adv₀_le_found`, `rewinding_le_found`, `selfClash_le_found`): an explicit break, and no assumption
  on the hash.
* **Completeness**, `complete_of_fitted_play` (`Complete/Play.lean`), over `ω`: at a setting `Session.fitted` builds, on
  every witness that satisfies `t` (`Traced`) and every tape, the execution against the honest prover (`honestArgs`) is
  accepted with probability at least `1 - 2 (m - 13) / 2^128`. Hypotheses: `PlanAgrees` and `Served`, both decidable,
  and the first message's length: no assumption.

No statement here uses an idealized primitive or restricts the prover's computation.

## How Verity uses it

As the base argument of SPOT. `spot_flock` (`Spot/Leaves.lean`), for any sequence of stages, is a COUNT over every
sequence of challenges, the live coins and the extractor's seeds. Its error is one minus the design's coverage, Flock's
knowledge count summed over the selected blocks, and the collisions it returns as runs. `spot_flock_registered`
(`Spot/Sixteen.lean`) is its value at Core's stages and a registered table of sixteen blocks of two, at the rate 31 of
32. Props still to be proved there: `Reads` (Core's request is read as the selected child's setting), the decoders'
`fixed`, `read₁` and `read₂`, and `knows`, a bound on Flock's knowledge error. The layout's accept and check are runs of
the executable.

It is not an instance of Core's `Coverage.sound` (`experimental/security/Proofs/Protocols/SPOTSoundness.lean`), which
assumes `Commitment.Binding` of the opening relation: that is false of Flock's row commitment (`not_binding`,
`Spot/NotBinding.lean`).

## Not established

* Zero knowledge of Flock: it has none. Masked Flock has the special honest-verifier form only.
* A kernel-checked setting at which the hypotheses hold together: `setting`'s accept, `Served` and the circuit file's
  parse are evaluated by running them.
* A bound on the error that does not read the prover: its terms are at the numbered reply
  `numbered (remembered s.schedule.turns σ)`.

## Files

Each statement above is derived from one on the numbered loop, which no statement above reads (`Headline.lean`,
`Complete/Conditions.lean`; `playAtWith_accepts` is the step).

* `Table/`: one compiled table game under a leaf scheme, its errors and its extractor.
* `Run/`: Core's run is a play of that game.
* `Statement/`: a witness of the table's statement is one of the executable's.
* `Complete/`: the honest prover, and the verifier's accept of its run.
* `Masked/`: masked Flock. `Spot/`: SPOT over Flock.
-/
