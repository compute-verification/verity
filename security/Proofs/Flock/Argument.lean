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
import Proofs.Flock.Argument.Statement.Unshared
import Proofs.Flock.Argument.Statement.Registered
import Proofs.Flock.Argument.Complete.Reply
import Proofs.Flock.Argument.Complete.Run
import Proofs.Flock.Argument.Complete.Frames
import Proofs.Flock.Argument.Complete.Setup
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
import Proofs.Flock.Argument.Composed
import Proofs.Flock.Argument.TwoStage.Registered
import Proofs.Flock.Argument.TwoStage.Fibre
import Proofs.Flock.Argument.TwoStage.Run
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

Flock is an interactive argument for one statement of the executable verifier: a circuit table and its ports. A reader
starts here. Masked Flock's entry is `Masked/PlayZk.lean`.

## What is fixed, and what the prover chooses

* Fixed before any coin: the setting `s` (`Session.setting p sample bound = .ok s`: the profile's files, the sample,
  the frame length). Setup fixes from it the statement `t`, the session's turns and its graph `graphWith Plain.ops s`.
  The prover is fixed too: a `Rounds.Execution.Strategy σ`, a function from the sequence of everything delivered to its
  turns so far to its next message or a refusal.
* The verifier's first message `first` (the coin tree's root and key) is a parameter of every statement. Its live
  coins `ω : Live s` are uniform, one draw an execution.
* In an execution the prover chooses nothing but σ's values: its message at a turn is σ of what was delivered up to
  that turn, so it reads no later coin (`Rounds.Execution.Strategy.fixed`). The execution is `playAt s first σ ω`:
  Core's `Rounds.Execution.play` of the graph against the reply table σ induces.

## What acceptance establishes

Each statement is about `play`, for every σ. Each takes `PlainTags` and one table (`count ≤ 1`), read off the
profile:
no assumption. τ is the table game's strategy the prover gives.

* **Soundness**, `sound_of_setting_play` (`Play.lean`), a probability over ω: on a statement with no witness the
  execution returns the verdict one with probability at most `soundError H512 enc512 leaf512 τ` =
  `epsMinus τ + √(2^logLen₀·2q₀·adv₀L τ)`. Hypothesis: `Claims.Json.Good s.sample`, a decidable property of
  the
  sample: no assumption. The error's prover terms are probabilities that named finders output a SHA-512 collision
  (`soundError_le_found`): an explicit break, and no assumption on the hash in the theorem.
* **Knowledge soundness**, `knowledge_sound_of_setting_play` (`Play.lean`), a probability over ω and the coins of
  `K ≥ 1` reruns: the extractor reruns `play`, reads each execution's log, and fails to return a witness of an
  accepted execution with probability at most `knowledgeError … τ K` = `epsMinus τ + (K·adv₀L τ +
  2^logLen₀/(e·K))`.
  Hypotheses: `Good` as above; `PlanAgrees`, decidable, evaluated in the kernel at one size (`planAgrees_25_22_8`)
  and the caller's to check elsewhere. The prover terms are collision finders' (`knowledgeError_le_found`): an
  explicit break.
* **Completeness**, `complete_of_fitted_play` (`Complete/Play.lean`), a probability over ω: at a setting
  `Session.fitted` builds, on every witness that satisfies `t` (`Traced`) and every tape, the execution against the
  honest strategy (`honestArgs`) returns the verdict one with probability at least `1 - 2 (m - 13) / 2^128`.
  Hypotheses: `PlanAgrees` and `Served`, both decidable, and the first message's length: no assumption.
* **Two-stage SPOT over Flock on Core's `spot`**, `two_stage_core_registered_strategy` (`Spot/Projects.lean`), a
  COUNT over both challenges, the selected instance's live coins and the extractor's seed, each point once. The
  prover is any `Strategy τ` of the graph Core compiles from `Rounds.spot` with Flock's session (`moves`) for each of
  `n ≥ 1` requests, and the event is Core's `play` of that graph against τ returning the verdict one (`won`). The
  error terms read τ as its stage-two message `stageReply` and its session strategies `sessionOf` (`factored`: τ
  reads no later coin, `reply_same`; what Core's `normalize` of `spot` projects is proved, `projects_spot`).
  `rate_drawn` (`Spot/Drawn.lean`) reads the count as a probability over the two challenge messages as Core's coin
  turns draw them, each uniform among the lists of its width: where a block is incorrect at the extracted stage-one
  trace, the average over both messages of the probability of the verdict one is at most `31/32` plus the average
  of `knowledge + pairTerm` over the bits the decoders do not read; `BoundOn.unexplained_played` is the
  failed-extraction half at one filling, with no `31/32`. By kind: `31/32` is Core's coverage of the
  sixteen-by-two layout, no assumption; `knowledge` is Flock's knowledge error at each selected instance, whose
  prover terms are collision finders', an explicit break; `pairTerm` counts the pairs of runs that read a committed
  entry two ways, each a collision the theorem returns (`Extracted.unbound_collides`), with no finder reduction yet.
  **Props still to be proved** for concrete choices: `Reads` (Core's request is read as the selected child's
  setting), `fixed`, `read₁` and `read₂` (the declaration's design and the decoders), and that each challenge
  message is one block or child and one filling (`rate_drawn`'s `e₁`, `e₂`). One child is selected for each pair of
  challenges. The layout's accept and check (`accepted`, `ok`) are runs of the executable.

No plain statement uses an idealized primitive.

## How Verity uses it

The Lean application is `two_stage_core_registered_strategy`: Core's two-stage SPOT instantiated with Flock, on
Core's `spot` and Core's execution, against any strategy. It is in extraction form and is not an instance of Core's
`Coverage.sound` (`experimental/security/Proofs/Protocols/SPOTSoundness.lean`): that theorem assumes `Commitment.Binding` of the
relation a request's claim is read in, which is false of the opening relation of Flock's row commitment
(`not_binding`, `Spot/NotBinding.lean`). `Coverage.sound` would give this statement as a corollary with four changes:
`Binding opens` dropped for a relation exhibited run by run, the runs outside it charged; `read` taken as the
plurality over runs; `BaseSound` replaced by a knowledge count with an extractor; and the bound additive.
`two_stage_run_play` (`TwoStage/Play.lean`) is the corresponding bound at the executable registered graph
(`Registered.graph`), a probability over that run's own coins, under `Fits`.

## Not established

* Zero knowledge of Flock: it has none. Masked Flock has the special honest-verifier form only.
* A kernel-checked witness that the hypotheses hold together at a fitted setting: `setting`'s accept, `Served` and the
  circuit file's parse are evaluated by running them. Runtime evidence only.
* Error terms in σ: they read the prover as the numbered reply `numbered (remembered s.schedule.turns σ)`.
* `Reads`, the decoders' Props and the pair term's finder, above; at the registered graph, `Fits.Total` and `Fits.Unshared`.

## The proofs' internal form

Each statement above is derived from one on the numbered loop (`Rounds.Protocol.interact` on `protocol s`):
`sound_of_setting`, `knowledge_sound_of_setting` (`Headline.lean`), `complete_of_fitted` (`Complete/Conditions.lean`),
`two_stage_run` (`TwoStage/Run.lean`). The numbered run is the graph's against a handler (`graphRunAtWith_eq`), a
handler's run is Core's `play` (`Rounds.Execution.interact_play`), and in the session a strategy is a function of its
turn's arguments (`graphOf_strategy`, `twoStage_strategy`). No construction or statement above reads the numbered loop.

## Files

* `Play.lean`, `Complete/Play.lean`, `TwoStage/Play.lean`, `Masked/Play.lean`, `Masked/PlayZk.lean`: the statements on
  Core's execution. With `Graph.lean` and `Run/Graph.lean` (the run of a graph against a handler: `liveG`,
  `graphRunAtWith`, `accepted_graph`, `sound_of_setting_graph`, `knowledge_sound_of_setting_graph`) they are roots of
  their own, which this module does not import.

* `Table/`: one compiled table game under a leaf scheme. Its soundness (`sound`), its extractor and knowledge
  soundness (`rerun_sound`, `knowledge_sound`), one extractor for a family of statements, the errors' prover
  terms as collision finders (`soundError_le_found`, `knowledgeError_le_found`), the errors' numbers at the
  deployed schedule, and what the verifier sees of a play (`Table/Path.lean`, for zero knowledge).
* `Run/`: Core's run is a play of that game. The live coins as the game's coins, the record written from the
  run's messages read back, the retained rounds decoded, the strategy that follows a prover, and from them
  soundness and knowledge soundness at Core's run for a setting in scope (`Run/AtSetting.lean`).
* `Statement/`: the executable's statement. `Plain.setup`'s accept gives the table and ports the executable
  reads (`Statement.table`, `Table.ports`), placed in the table game's statement with rows that open, and the
  table the verifier sets up for a selected child of a registration: that it has one (`Statement/Tabled.lean`)
  and the size its circuit fixes (`Statement/Shape.lean`). An accepted run's statement has no shared rows
  (`Statement/Unshared.lean`).
* `Complete/`: the honest prover of the game through the simulation, the honest reply function of Core's
  rounds, the proof frames it writes read back (`Complete/Frames.lean`) and the setup it shares with the verifier
  (`Complete/Setup.lean`). At Core's run: the coins the honest prover is refused on and their bound
  (`Complete/Outer.lean`), Core's run against the honest reply read as the verifier's decision on the honest
  messages (`Complete/Honest.lean`) and as `Plain.verify` on the record written from them
  (`Complete/Decision.lean`), and the honest session's two repetitions unrolled (`Complete/Reps.lean`).
  At a setting `Session.setting` built (`Complete/Built.lean`), the session returns and sends one body a round
  (`Complete/Session.lean`), its rounds are recorded (`Complete/Rounds.lean`), the verifier's checks before a
  repetition and its proof files' decoding pass (`Complete/Checks.lean`), and the record is in its canonical text and
  holds the setting's sample (`Complete/Text.lean`, `Complete/Sample.lean`).
  The record decodes to the session its messages hold (`Complete/Decodes.lean`), each step of a repetition's check
  replays on the prover's rounds (`Complete/Replay.lean`), and `Plain.verify` accepts (`Complete/Assembly.lean`).
  **Completeness at Core's run**: `complete_of_setting` (`Complete/Setting.lean`) proves `RunComplete`
  (`Complete/Run.lean`) for a setting whose frames hold the honest proof files (`FramesFit`) and whose files the
  executable's later refusals take (`Served`), the first an inequality on sizes and the second decidable. For a
  session whose frame length the executable computes from the circuit (`Session.fitted`), `complete_of_fitted` drops
  the first (`Complete/Conditions.lean`).
* `Headline.lean`: soundness and knowledge soundness on the numbered run.
* `TwoStage.lean`: two-stage SPOT over Flock at Core's run, with the instances and their selection as
  hypotheses. An instance is any profile's (`Argued`: its setting, table, ports, knowledge error and knowledge
  soundness at `runAtWith`), so `Selects`, `BoundOn`, `Bound` and `two_stage_table` are stated once; the plain one is
  `Instance.argued`. `Composed.lean` discharges both from the executable's accepts, and gives the masked instance
  (`Masked.Child.argued`, from `simulatesZk` and `planAgreesZ`, with no plan premise).
* `TwoStage/Registered.lean`: Core's run of the registered two-stage protocol against one reply function, what
  an accepted run of it holds (`accepted_inner`), and what is taken of the registration (`Fits`).
* `TwoStage/Fibre.lean`: the two-stage prover a reply is at each value of the first challenge's unread bits,
  and the bound of the registered run's verdict in one such fibre (`two_stage_fibre`).
* `TwoStage/Run.lean`: the registered run over its own uniform coins, the average of the fibres
  (`two_stage_run`, `two_stage_run_25`, `two_stage_run_unexplained`).
* `Spot/`: Flock under Core's `spot`, roots of their own. `Interaction.lean`: Flock's session as the argument of
  one request (`moves`). `Replay.lean`, `Heard.lean`, `Accepted.lean`: ONE accepted replay of `spot` is an accepted
  run of Flock for the selected child. `Extracted.lean`: the counts, the event Core's replay. `Strategy.lean`: the
  counts and rates, the event Core's `play` against a strategy that is a stage-two message and session strategies
  (`Factored`). `Delivery.lean`, `Prefix.lean`, `Simulate.lean`: any normalized graph, with nothing of Flock or SPOT:
  ONE run turn by turn (`graph_turns`), two runs agreeing as far as their replies (`play_prefix`), one strategy on two
  tapes (`reply_same`). `Shape.lean`: the turns of `spot` over `moves`. `Factor.lean`: `Factored` for every strategy,
  given `Projects`. `Slots.lean`: the slots Core's `normalize` reserves, fragment by fragment (`Reserves`), with
  nothing of Flock or SPOT. `Projects.lean`: `Projects` proved (`projects_spot`), and the count for every strategy.
  `Drawn.lean`: the rate over the challenge messages as drawn. `NotBinding.lean`: why the binding route is closed.
* `Masked/Table.lean`: the masked table of what masked setup returns (`maskedTable_of_setupHidden`): over the
  statement this chain reads, with a mask slot (`MaskSlot`) and at Flock ZK's parameters (`TabZK.M1`).
* The masked profile (`Masked.ops`) differs from the plain one in `Ops` alone, and the run's lemmas that read only
  the decision are stated once over `o : Ops` (`Run/Ops.lean`: `settingWith_ok`, `decisionWith_verify`,
  `verifyWith_ok`; `Run/Session.lean`: `runAtWith`, `acceptsWith_out`), the plain ones read at `Plain.ops`.
  Knowledge soundness from a simulation is stated once over the game (`knowledge_sound_sim`), with the plain table
  (`knowledge_sound_code`) and the masked table (`Masked/Knowledge.lean`, `knowledge_sound_masked_code`) its instances.
* `Run/Simulate.lean`'s play is stated once over a table game of two repetitions (`Reps`): the strategy that follows
  the prover round by round, what the extractor reads of it (`Reps.play_read`) and that an accepted run is an accepted
  play (`Reps.play_accepted`), at any profile's protocol. The plain table (`Scope.reps`, `tablePlay`, `simulates`) and
  the masked table (`Masked/Simulate.lean`'s `maskedReps`) are its instances.
* `Masked/Plan.lean`: the masked chain's statements at Core's run, at `Masked.ops`. `Masked/Setup.lean` proves the
  first two: masked setup gives the deployed masked table (`maskedTable_of_setup`) and the masked decision is
  `Zk.verify` on the record written from the messages (`decisionIsZkVerify`). `Masked/Simulate.lean` proves that Core's
  masked runs are plays of the masked table game (`simulatesZk`), from the decoder at the masked table (`decodesZ`)
  and an accepted masked run's `Zk.verify` (`accepted_verifiedZ`), where the masked repetitions draw the plan's coins
  (`Plan.PlanAgreesZ`). `Masked/TableCoins.lean` proves that at every setting `Masked.setting` builds (`planAgreesZ`): a
  masked repetition's coins (`repCoinsZ`, `shapeRepZC`, which leaves the list after a refused opening by `Shape.skip`)
  are the executable's round plan (`PlanAgreesZ'`, decidable, `planAgreesZ'_of_schedule` wherever `Zk.schedule`
  accepts; `planAgreesZ'_25_22_8` and `repCoinsZ_25_22_8` at the fixture's size, where the game's coins are the
  executable's 100 rounds; `repCoinsZ_eq_planZk` against `Masked/Complete.lean`'s closed form). The skip never weakens
  the plain chain (`shapeRepC_noSkip`, `Scope.repShape_noSkip`: `Shape.NoSkip`) and never admits an accepted run: an
  accepted run's walk ends fitted (`Reps.accepted_fits`), and a walk that takes a skip ends unfitted (`walk_skip`,
  `walk_false`). `Masked/Headline.lean` proves the masked headlines, `knowledge_sound_of_masked_setting` and
  `sound_of_masked_setting`, from them, with no premise beyond the setting's. `Masked/Collisions.lean`
  bounds the masked knowledge error with every prover term its deployed finder's collision probability
  (`Masked.knowledgeError_le_found`), as `Table/Collisions.lean` does the plain one's.
* `Masked/Complete.lean`: completeness of the masked (`--zk`) run, `Masked.protocol s`, against the honest masked
  replies (`honestReplyZk`, `honestReplyWith` at the deployed pure masked session on the witness with its mask slot set
  from the tape, which satisfies the statement where the witness does: `traced_maskW`). The coins the honest prover is
  refused on (`RefusedZk`, the deployed `BadZk` read at Core's coins) have probability at most `δZk t`
  (`pr_refusedZk_le`, proved: Core's live coins are the deployed coin vectors truncated, `pr_toLive`; what it takes of
  the setting holds at every one `Masked.fitted` builds, `refusedZk_guards`). Outside them the run is accepted
  (`Masked/Accepts.lean`, `accepts_off`, for the honest prover that refuses an outer coin `1`, `honestReplyZkR`, whose
  run there is `honestReplyZk`'s, `accepts_off_pure`), so `complete_of_masked_fitted` is completeness within `δZk t`.
  The chain: Core's coins as the deployed proof's good coins (`Masked/LiveCoins.lean`), the verifier's accept of a returned repetition
  from the deployed table-level theorems and its file within the executable's frame (`Masked/Rep.lean`), the plan's
  coin counts from that accept (`Masked/Counts.lean`), and the session as its two repetitions (`Masked/Session.lean`).
  The plain chain's lemmas on the run, the record and the decision are stated once over a session and a mode
  (`Causal`, `acceptsWith_honest_verify`, `Stated`, `record_decodes_run`, `recorded_of`, `verifyWith_of`), the plain
  theorems their instances.
* `Masked/Zk.lean`: SHVZK of the masked run. The tape window (`windowZk`: the nonce and one executable cell), a reading
  of the table model at Core's coins (`CoreReading`: the coins, and the messages from a nonce and the model's output),
  the simulator (`simZk`: a uniform nonce and the table simulator's output at Core's coins, run as Core's messages), and
  `shvzk_of_reading` within `2·|LeafPos|·δ₁` from `Realizes`, at any honest prover; `εZk_le` gives `2^-128` under
  `PinnedGapSmall`, and `nPreZk_le` the table's at most `2^64` pre-final leaves at `25 ≤ m ≤ 35`, `k_log ≤ m`.
* `Masked/Prover.lean`: the honest masked prover (`honestReplyZkR`: `honestReplyZk`, sending nothing once a
  repetition's outer coins hold a `1`, `StopsAt`, as the deployed frame's `refuse_outer` does; the pure session does
  not refuse there, and its stop there is witness-dependent). Outside `OuterOneZk` its run is `honestReplyZk`'s
  (`runAt_honestReplyZkR`, by `fold_congr` and `reached_reply`: on a reached history every answer is Core's).
* `Masked/Reading.lean`: the concrete reading
  `readingZk s t Tz`: the coins `czZk` (every field the element of Core's answer the masked session reads it at, `β`
  and `ρ` at `RefusedZk`'s rounds) and the messages `msgsZkR` (the honest reply's layout, `msgsOfRun`, of `sessionCut`
  answered by Core's coins on the model's view or cut, refusing as `honestReplyZkR` does). The model's witness is valid
  (`valid_witZk`) and its region values public (`publicRegions_of_setup`), and `shvzk_masked_fitted_at` is SHVZK within
  `2·nPreZk t·δ`, where hm96 hides at `δ`, for the one simulator `simZk (readingZk s t y.table) w0` at the public
  sample setup's table, from the law `LawZk`; the leaf count is proved (`nPreZk_le_of_fitted`).
* `Masked/Law.lean`: `LawZk` from `PointFull`, the honest session's messages at Core's answers, in proved steps: the
  window (`lawZk_of_point`: a map with fibers of one size keeps a uniform draw, `uniform_map_fibers`, the window's cell
  read as the model's randomness by `cellRandZk`), the run (`pointAt_of_run`, `fold_congr`), the answers
  (`pointRunAt_of_ans`: on the reading's run every answer before a reply is Core's, `entry_coins`), the session's
  causality (`honestMsgA_congr`, by `PI.sim`) and its sends (`sendsFitZk_of_fitted`).
* `Masked/Point.lean`: `PointFull` from parts (`pointFull_of_tableId`), each about the one table, Core's answers and
  the cell: the table a `ZkTab`'s (`TableIdZ`, proved at the headline's: `tableIdZ_of_sample`), the stopped runs'
  bodies before a seen refusal (`SessionZ`), the runs' prefixes (`PrefixZ`), the stop at a seen throw (`StopZ`) and the
  runs' ends (`FinZ`); `lawZk_of_parts` is `LawZk` at the headline's table from them.
* `Masked/Shvzk.lean`, a root of its own with the files it closes over (`Masked/Stops*`, `Masked/Sources/*`,
  `Masked/Assemble.lean`, `Masked/Final*`): the four parts (`sessionZ`, `prefixZ`, `stopZ`, `finZ`) and the headline
  `shvzk_of_masked_fitted` (and `_key`). Its module docstring lists what the headline does not say. This file does not
  import it.
-/
