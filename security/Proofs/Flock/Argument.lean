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
# Flock at Core's run: the reader's map

What is proved about the plain Flock argument at Core's run, from the table game up to the setting `Session.setting`
builds. Core's run is the execution of the session's graph against any handler (`Rounds.Graph.interact` on
`Session.graph`). The proofs read it as the numbered loop on the session's rounds (`Rounds.Protocol.interact` on
`protocol s`, which no construction or public statement reads), and the bridge shows the two are one run
(`graphRunAtWith_eq`, from `Rounds.Graph.interact_closed`). A statement below is on the numbered run unless its name
ends in `_graph`.

* `Run/Graph.lean`: the run at graph execution. `graphRunAtWith` executes a profile's graph against the handler in
  which the verifier follows on its live coins and every other action is the prover's (`liveG`). It is `runAtWith`
  against the numbered reply the handler is, with the verdict read off (`graphRunAtWith_eq`), and it accepts exactly
  when that run does (`accepted_graph`, `acceptsG_eq`).
* `Play.lean`: the headlines on Core's execution (`Rounds.Execution.play`), with no handler in their statements and
  the prover any `Rounds.Execution.Strategy`: `sound_of_setting_play` and `knowledge_sound_of_setting_play`, from
  their `_graph` counterparts through `Rounds.Execution.interact_play` and `graphOf_strategy`. This file and the
  two graph files are roots of their own, which this module does not import.
* `TwoStage/Play.lean`: the two-stage run's headlines on Core's execution for any strategy (`two_stage_run_play`,
  `two_stage_run_25_play`, `two_stage_run_unexplained_play`), a root of its own.
* `Complete/Play.lean`: completeness on Core's execution (`complete_of_fitted_play`), with the honest prover read
  from its turn's arguments (`honestArgs`); a root of its own.
* `Masked/Play.lean`, `Masked/PlayZk.lean`: the masked headlines on Core's execution (`sound_of_masked_setting_play`,
  `knowledge_sound_of_masked_setting_play`, `complete_of_masked_fitted_play`, `shvzk_of_masked_fitted_play` with the
  view Core's log), roots of their own.
* `Graph.lean`: the headlines at graph execution, each from its numbered counterpart: `sound_of_setting_graph` and
  `knowledge_sound_of_setting_graph` (through `Security.KnowledgeSound.execution`: the extractor reruns the graph and
  reads each run's record).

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
* `Headline.lean`: the theorems a reader starts from, below.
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

The headlines, each for a setting `s` with `Session.setting p sample bound = .ok s`:

* `sound_of_setting`: Core's run is accepted on a statement with no witness with probability at most the table
  game's `soundError`. It takes the plain circuit profile's tag class (`PlainTags`), one table
  (`count ≤ 1`) and a printable sample (`Claims.Json.Good`; `good_subset` for a sample `Plain.subset` writes,
  and `sound_of_subset_setting` drops it for a sample that decodes as a subset).
* `knowledge_sound_of_setting`: `Security.KnowledgeSound` at Core's run with the table game's `knowledgeError`.
  It takes the same three, `reruns ≥ 1`, and `PlanAgrees`, a decidable fact of the statement's shape
  (`planAgrees_25_22_8` is one).
* `instance_of_setting`: every field `Instance` (`TwoStage.lean`) asks of one selected statement, under the
  same three, with the simulation under `PlanAgrees`.
* `Premises.selects` (`Statement/Registered.lean`): every field of `Selects` (`TwoStage.lean`) for the setting
  the verifier sets up for a selected child, against a registered table of the same tags, circuit file and
  tables whose layout the verifier accepts.
* `two_stage_table` (`TwoStage.lean`): SPOT's two-stage bound over Flock at a registered table whose layout the
  verifier accepts and checks, of sixteen pairs. It takes the instances and `Selects` as hypotheses.
* `two_stage_registered` (`Composed.lean`): the same bound with both discharged by the two theorems above. It
  takes the executable's accepts for the registered table and for each selected statement, each child on the
  registered table's tags, circuit file and tables, `PlanAgrees`, sixteen pairs, the layout's check and
  `reruns ≥ 1`; the family of children is the caller's.
* `two_stage_run` (`TwoStage/Run.lean`): the bound at the registered protocol's own run. Over the run's uniform
  coins (`Registered.Coins`), for ANY reply function, the run ends with the verdict one while the harm holds of
  what the extractor returns with probability at most `31/32` and the average of the fibres' slack. A run that
  throws, omits a message or sends a malformed one is in the space and is not accepted. It takes nothing of
  the prover and nothing of sampling; of the registration it takes `Fits` (`TwoStage/Registered.lean`), two
  of whose statements are **not proved** (`Total`, `Unshared`) and one is a decidable `PlanAgrees`, and the
  layout's accept and check.
  `two_stage_run_unexplained` is the failed-extraction half (the verdict one with a needed block the extracted
  traces do not explain), and `two_stage_run_25` the bound in numbers where every selected statement is
  `At25` and the finders are below `κ` (`Numbers.lean`); its pair term has no reduction to a finder yet.
* `complete_of_setting` (`Complete/Setting.lean`): completeness. On every witness that satisfies the table's
  statement, Core's run against the honest replies (`honestReply`) is accepted except with probability
  `2 (m - 13) / 2^128` over the live coins. It takes the plain profile's tags, one table, `PlanAgrees`, `FramesFit`,
  `Served` and a first message of its turn's length.

* `complete_of_masked_fitted` (`Masked/Accepts.lean`): masked completeness at Core's run within
  `δZk t = (2 (m − 13) + 2 + 4 + 4m)/2^128`, for a setting `Masked.fitted` builds at the plain profile's tag class and
  one table that passes the checks `Masked.verify` makes and `Masked.setup` does not (`ServedZk`).
* `Masked.shvzk_of_masked_fitted` (`Masked/Shvzk.lean`): masked SHVZK at Core's run within `2·nPreZk t·δ`, at every `δ`
  at which hm96 hides at the pinned key, for the honest prover that refuses an outer coin `1` (`honestReplyZkR`) and
  the one simulator `simZk (readingZk s t y.table) w0` at the public sample setup's table.
  `Masked.shvzk_of_masked_fitted_key`: within `2^-128` under `hash-derived-key`. The pinned key's own gap is not bounded
  here, so the first has no number without that premise. Not shown: that the deployed prover's frames are
  `honestReplyZkR`'s, and, in Lean, that a fitted setting with a satisfying witness exists.

No headline takes a hypothesis on the circuit, a hash or a codec: collisions enter through the errors' terms.

**The headlines, plain and masked.** Each at a setting the profile builds (`setting`, `Masked.setting`; `fitted`,
`Masked.fitted` for completeness and SHVZK), the plain tag class, one table; σ is the strategy the run's prover
gives, `K ≥ 1` the reruns.

| Headline | Plain (`Plain.ops`) | Masked (`Masked.ops`, `--zk`) |
|---|---|---|
| Soundness | `sound_of_setting`; error `soundError H512 enc512 leaf512 σ` = `epsMinus σ + √(2^logLen₀·2q₀·adv₀L σ)`; no premise | `Masked.sound_of_masked_setting`; error `Masked.knowledgeError execArith hs512 y.table K σ` at every `K`; no premise |
| Knowledge soundness | `knowledge_sound_of_setting`; error `knowledgeError … σ K` = `epsMinus σ + (K·adv₀L σ + 2^logLen₀/(e·K))`; premise `PlanAgrees` (decidable; `planAgrees_25_22_8`) | `Masked.knowledge_sound_of_masked_setting`; error `Masked.knowledgeError … K σ` = `epsSZ σ + K·adv₀SZ σ + 2^logLen₀/(e·K)`, `Tz.bound ≤ 2^-203`; no premise (`planAgreesZ`) |
| Completeness | `complete_of_fitted`; error `2·(m − 13)/2^128`; premises `PlanAgrees`, `Served` (decidable) | `complete_of_masked_fitted`, for the honest prover that refuses an outer coin `1` (`honestReplyZkR`); error `δZk t`; premise `ServedZk` (the checks `Masked.verify` makes and `Masked.setup` does not) |
| SHVZK | none: the plain run is not zero knowledge | `Masked.shvzk_of_masked_fitted_key` (`Masked/Shvzk.lean`), for the honest prover that refuses an outer coin `1` (`honestReplyZkR`); error `2^-128`; premise `hash-derived-key` (`shvzk_of_masked_fitted`: `2·nPreZk t·δ` where hm96 hides at `δ`); the prover is the analysis's session, not shown equal to the deployed one |
| Two-stage SPOT | `two_stage_run`; bound `31/32 + avg_{ρ,φ} slack`; premises `Fits` (`Total`, `Unshared` open; `Registers`; `PlanAgrees`), `accepted`, `ok` | not stated at the registered run: the masked instance (`Masked.Child.argued`) and the chain to `two_stage_table` are profile-generic (`Argued`); the registered run (`TwoStage/*`: `Child`, `Fits`, `Registered.protocol`) and `Selects` from the registration (`selects_registered`) read the plain profile |
-/
