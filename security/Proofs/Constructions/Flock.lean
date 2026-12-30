module

public import Proofs.Constructions.Flock.Verifier
public import Proofs.Constructions.Flock.Play
public import Proofs.Constructions.Flock.Complete.Play
public import Proofs.Constructions.Flock.Masked.PlayZk
public import Proofs.Constructions.Flock.Masked.Children
public import Proofs.Constructions.Flock.Masked.Numbers
public import Proofs.Constructions.Flock.Witness.Hypotheses
public import Proofs.Constructions.Flock.Spot.Rate

/-!
# Flock and masked Flock: from each headline to the executable verifier

## 1. The object
Flock is an interactive argument that one circuit is locally correct against commitments to its inputs and outputs.
Masked Flock is the same argument with its algebraic messages masked and the masks' consistency proved (VEIL).

* The verifiers are `Plain.verify` (`experimental/evidence/Constructions/Flock/Plain.lean`) and `Masked.verify`
  (`experimental/constructions/Flock/Masked.lean`).
  Each is `Plain.verifyWith` at a flag and a tags function, in four steps: compare the sample;
  set up the statement `t`; run the deployed check (`Flock.verify` or `Flock.Zk.verify`); run the deployed refusals.
  `decisionWith` (`Session.lean` there) writes the record and calls it.
* A setting `s` is what is fixed before any coin: files, sample, schedule. The decision is the last turn of the graph
  `graphWith ops s`. One execution is `playAtWith ops s first σ ω` (`Play.lean`), Core's `Rounds.Execution.play` of it
  against the prover `σ`, accepted when it returns the verdict one. The verifier's first message `first` is a parameter
  and its live coins `ω` are uniform: no check opens them against `first`.
* Theorems: `Plain.verify_eq` (it is `verifyWith`, by definition); `plain_decide`, `plain_graph` (`Verifier.lean`),
  `Verifier.masked_decide` and `Verifier.masked_graph` (`constructions/Flock/Verifier/MaskedEqual.lean`): the decision
  and Core's graph are those of one dataflow program; `Verifier.plain_one`, `Verifier.masked_one`: so is the deployed
  check on one table; `playAtWith_accepts`: Core's play is accepted exactly when the run on numbered turns is. No
  theorem says that the deployed command runs these steps.

## 2. The headlines
(a) statement, (b) path, (c) hypotheses by kind, (d) error, (e) not shown. "The profile checks" are `FlockTags` and one
table (`count ≤ 1`), which `Prover.inputs_circuit` proves of all that `Plain.inputs` accepts. "The sample check" is
`Claims.Json.Good`, which `good_subset` proves of the samples the executable writes. No headline shows that a setup
accepts concrete files; `masked_complete_instance` does, for the completeness of masked Flock.

### Completeness of Flock: `complete_of_fitted_play` (`Complete/Play.lean`)
(a) PROBABILITY over the live coins that the honest prover is accepted, on every satisfying witness and every tape.
(b) → `RunCompleteWith.play` (`Complete/Play`, by `playAtWith_accepted`) and `complete_of_fitted`
    (`Complete/Conditions`) → `complete_of_setting` (`Complete/Setting`) → `RunComplete.of_refused` over `outerOne`,
    bounded by `pr_outerOne_le` (`Complete/Outer`), and, side by side, `accepts_honest_verify` (`Complete/Decision`: the
    run is accepted when `Plain.verify` accepts its record), `kernel_accepts` and `verifyWith_served` (`Complete/Assembly`)
    → `verifyWith_of`, whose premises are the four steps: `record_sample`, setup's accept, what `kernel_accepts` gives,
    the refusals (from `Served` and `record_check`). `kernel_accepts` reads each
    repetition's accept from `rep_accepts` → `Direct.plain_rep_mirrors` → `plain_repetition_accepts`
    (`Direct/RepetitionRun`): the verifier's program reads the prover's. Its final check accepts by `plain_settles`,
    which reads the deployed phases' replay on the prover's rounds (`zc_run`, `lc_run`, `sw_run`, `lg_run` in
    `Complete/Replay`, through `Lg.ligeritoWith_of` and `Lg.honest`). Its good coins read the deployed reduce phase's
    closed form (`zerocheckP_go`, `lincheckP_go`) and the claims' algebra (`claims_switch`).
(c) Checks on the files: `fitted`'s accept, the profile checks, `Served`, `PlanAgrees`. Size bounds: the frame under
    `2^32` bytes (in `fitted`'s accept), the length of `first`. Mathematics of the honest witness: `Traced t w`.
(d) `2 (m - 13) / 2^128`: an outer coin of a zerocheck is one.
(e) That such a witness exists. `PlanAgrees` is evaluated at one size only (`planAgrees_25_22_8`). Under the profile
    checks and `PlanAgrees`, the hypotheses on the setting hold exactly where `Plain.setup` accepts and a witness
    satisfies the statement it returns: `plain_hypotheses_iff` (`Witness/Reduce`), through `plain_setting_of_setup`.

### Completeness of masked Flock: `complete_of_masked_fitted_play` (`Masked/PlayComplete.lean`)
(a) As for Flock; the honest masked prover stops at an outer coin of one. `masked_complete_at` (`Witness/Complete`) is
    its value at one accept of `Masked.setup`, and `masked_complete_instance` (`Witness/Instance`) applies that at an
    accepted setup with no hypothesis left: the profile `profileC` (one copy16 unit, its input and output rows
    committed, on the verifier's two nets), the sample `sampleH` (its one unit), one table, the returned statement `tC`
    (`2^25` variables) and the witness `wC`. The files' digests are computed, each tied to its computation:
    `progHex_eq`, `dummyHex_eq`, `midNat_eq`, `mids_eq`, `metaH_eq`, `pub0` and `pub1`. `Witness/instance.sh` builds it.
    Under the profile checks, the hypotheses on the setting hold exactly where `Masked.setup` accepts with a frame
    under `2^32` bytes and a witness satisfies the statement it returns: `masked_hypotheses_iff` (`Witness/Reduce`),
    through `masked_fitted_of_setup` and `masked_setup_of_fitted`. `ServedZk` is apart: `masked_complete_at` takes it.
(b) → `complete_of_masked_fitted` (`Masked/Accepts`, by `playAtWith_accepted`) → `RunCompleteWith.of_refused` over
    `RefusedZk`, bounded by `pr_refusedZk_le` (`Masked/Complete`), and `accepts_off` → `accepts_off_pure` →
    `acceptsWith_honest_verify` (`Complete/Decision`) and `verifyWith_served` → `verifyWith_of`, at `record_sample`;
    setup's accept; `Zk.verify`'s accept, from `honest_masked` and `record_decodes_run`; the refusals, from `ServedZk`
    and `record_check`. `honest_masked` reads each repetition's accept from `rep_accepts` (`Masked/Rep`) →
    `Direct.masked_rep_mirrors` → `masked_repetition_accepts` (`Direct/RepetitionRun`): the verifier's program reads
    the prover's; its final check accepts by the deployed opening's completeness (`masked_settles`).
(c) As for Flock with `ServedZk` for `Served`, and nothing on the plan.
(d) `δZk t = (2 (m - 13) + 2 + 4 + 4 m) / 2^128`: outer coins of one; the inner proof's `β = 0`; dependent coins of
    level 0's pair; the mask's rank checks.
(e) That the deployed prover's frames are this prover's. That a witness exists is shown at that one setup
    (`traced_tC`, `Witness/Instance`) and is open at any other.

### Soundness and knowledge soundness of Flock: `sound_of_setting_play`, `knowledge_sound_of_setting_play` (`Play.lean`)
(a) PROBABILITY over the live coins, for any prover: on a statement with no witness, it is accepted. Knowledge: over
    these and the coins of `K ≥ 1` reruns, it is accepted while the extractor, which reruns Core's play and reads each
    log, returns no witness.
(b) → `sound_of_setting_numbered` (`Headline`, by `playAtWith_accepts`) → `Premises.sound` → `sound_at_setting`
    (`Run/AtSetting`) → `session_sound` (`Run/Sound`) → `live_sound` (`Run/Live`, the table game's error) and
    `accepts_verified` → `accepted_record` (from `decisionWith_verify`, `Run/Ops`) and `plain_verify` → `verifyWith_ok`:
    an accepted run passed `Flock.verify`. Knowledge: → `knowledge_play`, `knowledge_sound_of_setting_numbered` →
    `Premises.knowledge_sound_family` → `knowledge_sound_family_at_setting` → `session_knowledge_sound_family` →
    `session_knowledge_sound` → `knowledge_sound_code` (`Run/Knowledge`), at the simulation `simulates` (`Run/Simulate`,
    supplied by `knowledge_sound_family_at_setting`) → `accepts_verified`.
(c) Checks on the files: the accepts of `setting`, `table` and `Table.ports`, the profile checks; for knowledge,
    `PlanAgrees`. The sample check. A break returned: `soundError_le_found` (`Table/Collisions`) bounds each prover term
    by a named finder's chance of a SHA-512 collision.
(d) `soundError`: the oracle error (at most `2^-205` for a shape in range, `tableError_le`); for each repetition and
    level, `√(2^logLen · q · adv)`, `adv` the chance that two runs open a position there differently, so a square root of
    that chance times a factor in the millions of positions and queries; one run opening a position twice differently; `√(2^logLen₀ · 2 q₀ · adv₀)`, `adv₀` the chance that two runs open a level-0 position differently.
    `knowledgeError`: the first three, and `K · adv₀ + 2^logLen₀ / (e K)`.
(e) A number for every prover: the terms are at the game's strategy this prover gives, and the finders' work is not
    modelled. At `m = 25` (`At25`), with a primitive idealized (each named finder at this prover returns a SHA-512
    collision with chance at most `κ`, `FindersBelow`): at most `2^-205 + κ + 3368·√κ` (`sound_of_setting_play_25`), and
    `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b` at `2^(13+b)` reruns (`knowledge_sound_of_setting_play_25`, `Numbers.lean`).

### Soundness and knowledge soundness of masked Flock: `sound_of_masked_setting_play` (`Masked/Play.lean`)
(a) As for Flock; knowledge is `knowledge_sound_of_masked_setting_play`. `masked_hypotheses` meets the hypotheses at one
    accept of setup.
(b) → `sound_of_masked_setting_numbered`, `knowledge_sound_of_masked_setting_numbered` (`Masked/Headline`; the error is
    at `strategyZk`, the strategy `simulatesZk` builds) → `masked_knowledge_sound_at` → `knowledge_sound_masked_code`
    (`Masked/Knowledge`), through `simulatesZk` (`Masked/Simulate`) → `accepted_verifiedZ` → `accepted_record` and
    `masked_verify` (`Masked/Setup`) → `verifyWith_ok`: an accepted run passed `Zk.verify`.
(c) As for Flock at `Masked.setting`, and nothing on the plan (`planAgreesZ`). The break returned:
    `Masked.knowledgeError_le_found`.
(d) `Masked.knowledgeError`, for both, soundness at any `K ≥ 1`: the table's bound (at most `2^-203`,
    `TabZK.bound_le_m1`); roots for the levels (as for Flock), the pads (`√(N² · adv)`) and the commitment to `τ`; one run opening a position twice differently; `K · adv₀ + 2^logLen₀ / (e K)`.
(e) A number for every prover: as for Flock, the terms are at the game's strategy this prover gives (`strategyZk`).
    At `m = 25` and a bound `κ` on the named finders (`Masked.FindersBelow`): at most
    `2^-203 + κ + 17864·√κ + 2^(13+b)·κ + 2^-b` for both (`Masked.sound_of_masked_setting_play_25`,
    `Masked.knowledge_sound_of_masked_setting_play_25`, `Masked/Numbers.lean`).

### SHVZK of masked Flock: `shvzk_of_masked_fitted_play` (`Masked/PlayZk.lean`)
(a) ONE execution's view (every turn's result), its distribution over the honest prover's tape at each fixed `first` and
    coins: one simulator, given these and an arbitrary table of bits (`w0`, no satisfying witness), is close to it on
    every satisfying witness. `masked_shvzk_at`
    (`Witness/Hypotheses`) is its value at one accept of setup.
(b) → `ShvzkWithin.play`, `shvzk_of_masked_fitted` (`Masked/Shvzk`) → `shvzk_masked_fitted_at` (`Masked/Reading`) →
    `shvzk_of_reading_at` (`Masked/Zk`) → `coin_close_at`, with `lawZk` (`Masked/Shvzk`): the
    honest run is the table model's. The view's last entry is `Masked.verify`'s verdict.
(c) Checks on the files: `Masked.fitted`'s accept (with the frame's size bound), the profile checks. A primitive
    idealized: `Claims.Hm96Hiding … δ`, hm96 leaves hide under the pinned key.
(d) `2 · nPreZk t · δ` in statistical distance, `nPreZk t ≤ 2^64` the leaves sent before the last message. It is at most
    `2^-128` under `HashDerivedKeyHm96`, which is `δ = 2^-193` (`shvzk_of_masked_fitted_key_play`).
(e) Zero knowledge against a verifier that departs from the protocol; the simulator's efficiency; `δ` at the pinned key.

### SPOT over Flock: `spot_flock_registered` (`Spot/Rate.lean`)
(a) A count, so a PROBABILITY, over SPOT's challenges, every block's live coins and the extractor's seeds, for any
    prover of the composed graph, at sixteen registered blocks of two: no parent block is incorrect at a reference
    trace, or it is accepted at most this often. `rate_registered_25` (`Spot/Rate`) is its share of the runs.
(b) `rate_registered_25` → `TableCount.rate`, `spot_flock_registered` → `spot_flock_table`
    (`Spot/CoreStages`) → `spot_flock` (`Spot/Leaves`, any stages) → `leaves` → `session_accepts` (`Spot/Written`),
    and the library's `headline` with `lost_count` (`Spot/Leaf`) → `leaf_count` → `Argued.extractor_sound`. SPOT reads Flock only
    through the base-argument interface: `Argued` (`Spot/Argued`: a run, an error, knowledge soundness), filled by
    `Instance.argued` from `session_knowledge_sound`, and `Reads` (its check accepts only where `decisionWith` does).
(c) Checks on the files: each `Child`'s fields, the layout's accept and check, `At25`. A size bound: sixteen blocks. A
    break returned: rows opened two ways (`β`). A primitive idealized: `finders`, each named finder outputs a SHA-512
    collision with chance at most `κ` (`spot_flock_registered` takes instead `knows`, a bound on Flock's error). Each a
    `Prop` still to be proved at a deployed table: `registered`, `same`, `fixed`, `read₁`, `read₂`, `reads`.
(d) `31/32 + knowledge25 κ b + β / runs`: the challenges that miss an incorrect block; Flock's knowledge error at
    `m = 25`; the runs that depart from the reference, `β²` at most the entries times the colliding pairs of runs.
    Beside the path: `spot_flock_bounded` (`Spot/CoreStages`): Core's `Extracted.Bounded` for SPOT over Flock at Core's two
    stages, from the hypotheses of `spot_flock_table`, by Core's `two_stage_extracted` (as the library proves it) and
    `lost_count`; `extracted_core` identifies the two extractors. `Argued.knowledge_sound` (`Spot/Argued`): Flock at Core's run is knowledge sound over all the
    selected statements, one extractor for them all, in the form Core's `two_stage_sound` takes its base argument.
    `table_of_circuit` (`Statement/Tabled`): where the executable reads a table of one statement of a circuit, any other
    statement of it set up at a one-unit sample, with no shared rows, has a table and ports. That a first one exists is
    not shown.
(e) A bound on `β`; the same for masked Flock (`Masked.Child.argued` fills the interface and nothing reads it);
    completeness and zero knowledge of the composition.

### The verifier's cost: `accepted_steps` (`experimental/constructions/Flock/Verifier/Work.lean`)
(a) ONE execution of the verifier's dataflow program, for either mode. A step is one operation of the program
    (`workOf`; a conditional counts its longer arm). An accepted decision runs exactly the steps `sizeOf` gives from the
    setup, the schedule and the record's sizes, and any decision, refused or not, at most the program's own count
    (`any_steps`), which is that number wherever setup and the schedule are computed (`decision_work`).
(b) The lists read have their usual lengths, those the layout and the setting fix: in an accepted masked decision, both
    proof files' (`accepted_usual`); in a plain proof file, by its layout alone (`plain_usual`); in a record that decodes
    and lists the setting's proof files, its lists but for its rounds and their coins (`record_usual`).
(e) What a step costs: a digest is one step, whatever it hashes.

## 3. Still assumed, in one place
* Checks on the files: the setting's accept and the profile checks (all); `Served` (completeness); `ServedZk` (masked
  completeness); `PlanAgrees` (Flock's completeness and knowledge soundness, SPOT); the accepts of `table` and
  `Table.ports` (both soundness blocks, SPOT); the layout's accept and check, `At25` (SPOT). `Served`, `ServedZk`,
  `PlanAgrees`, `At25` and `FlockTags` have `Decidable` instances.
* The sample check (both soundness blocks, SPOT): no `Decidable` instance, and no lemma derives it from setup's accept.
  The decidable `PrintableJson`, inside `Served`, implies it.
* Size bounds: the frame (completeness, SHVZK), the length of `first` (completeness), sixteen blocks (SPOT).
* Breaks returned: SHA-512 collisions (both soundness blocks), rows opened two ways (SPOT). No commitment is assumed
  binding; Flock's row commitment is not (`Spot.not_binding`).
* Primitives idealized: `Hm96Hiding … δ` (SHVZK); SHA-512 against the named finders, `κ` (the numbers at `m = 25`, SPOT's
  rate).
* Mathematics of the honest witness: `Traced t w` (completeness, SHVZK).
* `Prop`s still to be proved: `registered`, `same`, `fixed`, `read₁`, `read₂`, `reads` (SPOT), and `knows` without `κ`.

## 4. Where things live
* `Play.lean`: soundness on Core's play. `Headline.lean`: the same on numbered turns. `Verifier.lean`: the program.
* `Table/`: one compiled game, its errors, extractor and collision finders. `Run/`: Core's run is a play of it.
* `Statement/`: a witness of the game's statement is one of the executable's. `Complete/`: Flock's honest prover and the
  verifier's accept; with `Masked/Accepts.lean`, the proof the headlines use today.
* `Masked/`: masked Flock's soundness, completeness and simulator. `Spot/`: SPOT over Flock. `Witness/`: the masked
  headlines' hypotheses from setup's accept. `Prover/`: the honest prover's programs are the deployed model's (`sessionP_graph`,
  `sessionPZk_graph`: each deployed session is its graph's evaluation, then printing).
  `Direct/`: a repetition's accept, on the dataflow programs run side by side: the one proof both completeness
  headlines read. `Shared/Reduce.lean`: a sumcheck's rounds as a fold, which it reads.
-/

@[expose] public section

namespace FlockArgument

example := @complete_of_fitted_play
example := @Masked.complete_of_masked_fitted_play
example := @Witness.masked_complete_at
example := @sound_of_setting_play
example := @knowledge_sound_of_setting_play
example := @sound_of_setting_play_25
example := @knowledge_sound_of_setting_play_25
example := @Masked.sound_of_masked_setting_play
example := @Masked.knowledge_sound_of_masked_setting_play
example := @Masked.sound_of_masked_setting_play_25
example := @Masked.knowledge_sound_of_masked_setting_play_25
example := @Witness.masked_hypotheses
example := @Masked.shvzk_of_masked_fitted_play
example := @Witness.masked_shvzk_at
example := @Spot.spot_flock_registered
example := @Spot.rate_registered_25

end FlockArgument
