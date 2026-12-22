import Proofs.Flock.Argument.Run.AtSetting
import Proofs.Flock.Argument.Statement.Output
import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Claims.JsonNorm

/-!
# What Core's run of one plain table takes, from the executable's accepts

`Premises s t tb l …` is what the executable accepted of a setting before any run: `Plain.setup`'s accept at
the plain circuit profile's tag class (`PlainTags`), `Statement.table`'s and `Table.ports`' accepts, the
setting's schedule and the statement's `fast100` levels. From it: the setting's `Scope` (`Premises.scope`), `hm96-sha512/v1` leaves and retained
rounds, the executable's table placed in the scope's statement (`Premises.placed`) and its rows opening
(`Premises.opens`).

`rerun_sound_ports` is the table game's knowledge soundness for the executable's statement at any leaf
scheme, from `TableAccepted` and `Table.ports`' accept alone. `Premises.sound` and `Premises.knowledge_sound` are the two headlines at Core's run from these, through
`sound_at_setting` and `knowledge_sound_at_setting` (`Run/AtSetting.lean`): both take a printable sample, knowledge
soundness also a plan that is the game's coins. `sound_of_setting` and `knowledge_sound_of_setting` are the
two for a setting `Session.setting` builds, with every hypothesis an accept, the tag class, the sample's form
or the decidable `PlanAgrees`; `instance_of_setting` is what `Instance` (`TwoStage.lean`) asks of one selected
statement.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open _root_.Flock (SessionSpec MerkleScheme PT_LOCAL Tags)
open Rounds (Message History)

section Table

open Verity.Game FlockSoundness.Accounting

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

/-- **The table's extractor is knowledge sound for the statement the executable states of it**, under any
leaf scheme. The executable accepted the table (`TableAccepted`) and `Table.ports` returned `l` on it; the
game's block R1CS `I.S` is `stmtOf` of the accepted statement (`hS`). At the salt addresses of the rows' salt
columns, over a fresh run and `reruns ≥ 1` reruns of any prover `σ`, the verifier accepts while `answer`,
read through the placement's witness map, is no witness of `t.statement l` with probability at most
`ε_know(σ, reruns)`. -/
theorem rerun_sound_ports {A : Arith F K} (hA : A.Correct) (H : List UInt8 → D)
    (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A) {tags : Flock.Tags}
    {cf pf : ByteArray} {coins : Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray}
    {st : Flock.Stmt} {t : Table} (a : TableAccepted tags cf pf coins tables draw partition program st t)
    (hS : I.S = Refine.stmtOf st (HiddenExec.setupHidden_wf a.setup).1 (Refine.regionsOf st))
    {l : Security.Ports t.circuit.Gate 1024} (hl : t.ports = .ok l)
    (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ salt : Fin l.length → Fin 1536 → Fin (2 ^ I.S.m),
      RerunSound (I.game H E Lf) (fun out => out.accepted = true) (fun w => (t.statement l).Holds Op.eval w)
        (answer A H E Lf I.S I.sch (listAll A I.sch) ((hS.symm ▸ a.placed : Placed t I.S).witness l salt)) reruns
        (fun σ => I.knowledgeError H E Lf σ reruns) := by
  obtain ⟨salt₁, hopen₁⟩ := a.opens hl
  obtain ⟨salt₂, hopen₂⟩ := hopen₁.cast hS.symm
  exact ⟨salt₂, rerun_sound_table hA H E Lf I _ l salt₂ hopen₂ reruns hK⟩

end Table

/-- **The tag class of the plain circuit profile**: an untyped, flat statement with hidden outputs, `hm96`
rows under `hm96-sha512/v1` leaves, whose session retains its rounds. `Tags.circuit` is one. -/
structure PlainTags (tags : Tags) : Prop where
  hidden : tags.hiddenOutputs = true
  hm96 : tags.hm96Rows = true
  leaf : tags.merkleLeaf = "hm96-sha512/v1"
  untyped : tags.typed = false
  flat : tags.isTmpl = false
  retain : tags.retainRounds = true

/-- **A setting `Session.setting` builds** holds `Plain.setup`'s accept on its profile and sample, its statement
has a `fast100` schedule, and its own schedule has the session's points and width. -/
theorem setting_schedule {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) :
    ∃ t sch, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧ _root_.Flock.fast100 t.m = some sch ∧
      s.schedule.points = s.spec.points ∧ s.schedule.mPts = s.spec.mPts := by
  unfold setting at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := except_bind_ok h
  obtain ⟨hello, -, h⟩ := except_bind_ok h
  split at h
  · rename_i rounds hr
    obtain rfl := Except.ok.inj h
    unfold _root_.Flock.RecVStar.repRounds at hr
    rcases hf : _root_.Flock.fast100 t.m with _ | sch
    · rw [hf] at hr; cases hr
    · exact ⟨t, sch, hs, hf, rfl, rfl⟩
  · cases h

/-- **A `fast100` schedule has two levels or more.** -/
theorem fast100_levels {m : ℕ} {sch : _root_.Flock.Schedule} (h : _root_.Flock.fast100 m = some sch) :
    ∃ l₀ l₁ rest, schedOf sch = ⟨(schedOf sch).m, (schedOf sch).k0, l₀ :: l₁ :: rest, (schedOf sch).ext⟩ := by
  have ha : Accounting.fast100 m = some (schedOf sch) := by
    rw [← fast100_schedOf]; exact congrArg (Option.map schedOf) h
  have h2 := (fast100_shape m _ ha).1
  rcases hl : (schedOf sch).levels with _ | ⟨l₀, _ | ⟨l₁, rest⟩⟩
  · rw [hl] at h2; simp at h2
  · rw [hl] at h2; simp at h2
  · exact ⟨l₀, l₁, rest, by rw [← hl]⟩

/-- **What the executable accepted of a setting**, with what its run takes beside the accepts: the schedule's
two points of the session's width the statement's `fast100` schedule with
its levels named. `premises_of_setting` gives all but the accepts for a setting `Session.setting` builds. -/
structure Premises (s : Setting) (t : _root_.Flock.Stmt) (tb : Table) (l : Security.Ports tb.circuit.Gate 1024)
    (sch : _root_.Flock.Schedule) (m k0 : ℕ) (l₀ l₁ : Accounting.Level) (rest : List Accounting.Level) (ext : ℕ) :
    Prop where
  tags : PlainTags s.profile.files.tags
  count : s.profile.files.count ≤ 1
  setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)
  points : s.schedule.points = 2
  width : s.schedule.mPts = s.spec.mPts
  schedule : _root_.Flock.fast100 t.m = some sch
  levels : schedOf sch = ⟨m, k0, l₀ :: l₁ :: rest, ext⟩
  table : table t = .ok tb
  ports : tb.ports = .ok l

namespace Premises

variable {s : Setting} {t : _root_.Flock.Stmt} {tb : Table} {l : Security.Ports tb.circuit.Gate 1024}
  {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
  (P : Premises s t tb l sch m k0 l₀ l₁ rest ext)
include P

/-- **The setting's scope.** -/
theorem scope : Scope s t sch m k0 l₀ l₁ rest ext :=
  have hl := plain_linkLayout P.tags.hidden P.tags.hm96 P.count P.setup
  { setup := P.setup, points := P.points, width := P.width, mPts := hl.1, schedule := P.schedule,
    levels := P.levels, wf := (plain_wf P.tags.hidden P.tags.hm96 P.count P.setup).1,
    regions := (plain_wf P.tags.hidden P.tags.hm96 P.count P.setup).2, layout := hl.2.2 }

/-- **The statement's leaves are `hm96-sha512/v1`.** -/
theorem hm96 : Hm96 t := plain_hm96 P.tags.hidden P.tags.hm96 P.count P.tags.leaf P.setup

/-- **The session retains its rounds.** -/
theorem retain : s.spec.retainRounds = true := by
  obtain ⟨hst, hspec⟩ := setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup
  rw [hspec]
  show t.tags.retainRounds = true
  rw [HiddenExec.setupHidden_tags hst]
  exact P.tags.retain

/-- **What the executable accepted of the table.** -/
theorem accepted : TableAccepted s.profile.files.tags s.profile.files.circuitFile s.profile.files.publicFile
    (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) s.profile.files.tables
    (some (_root_.Flock.norm s.sample)) s.profile.files.partition s.profile.files.program t tb :=
  tableAccepted_of_plain P.tags.hidden P.tags.hm96 P.count P.tags.untyped P.tags.flat P.setup P.table

/-- **The executable's table, placed in the scope's statement.** -/
noncomputable def placed : Placed tb P.scope.table.S := P.accepted.placed

/-- **The rows open**, at some salt addresses. -/
theorem opens : ∃ salt, RowsOpen P.placed l salt := P.accepted.opens P.ports

/-- **The session names its one table.** -/
theorem tables : s.spec.tables = #[s.profile.files.tags.table] := by
  obtain ⟨hst, hspec⟩ := setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup
  rw [hspec]
  show #[t.tags.table] = _
  rw [HiddenExec.setupHidden_tags hst]

/-- **The table game's strategy a prover of Core's run gives**, at the record's own wire and digest. -/
noncomputable def strategy (prover : Rounds.Reply Ask) (first : Message) :
    Game.Strategy (P.scope.table.game H512 enc512 leaf512) :=
  P.scope.strategy s.spec.dg (recordWire s.spec.mPts) P.hm96 (tapesDecode P.scope P.hm96 P.retain) prover first

/-- **Soundness at Core's run, from the executable's accepts.** For every prover and every first message, over
the uniform live coins, Core's run is accepted while the executable's statement `tb.statement l` has no
witness with probability at most `ε_sound(σ)`, for a sample that is a printable value (`Good`), which the
record's round trip reads (`recordReads`). -/
theorem sound (hgood : Claims.Json.Good s.sample) (prover : Rounds.Reply Ask) (first : Message)
    (hno : ¬∃ wit, (tb.statement l).Holds Op.eval wit) :
    Claims.Pr (accepts s prover first) ≤
      P.scope.table.soundError H512 enc512 leaf512 (P.strategy prover first) := by
  obtain ⟨salt, hopen⟩ := P.opens
  exact sound_at_setting P.scope first hgood P.tables P.hm96 P.retain prover
    fun _ hz => hno ⟨_, P.placed.holds l salt hopen hz⟩

/-- **Core's runs are plays of the table's game**, for a printable sample and a plan that is the game's coins:
the simulation the knowledge theorem reruns. -/
noncomputable def simulates
    (hplan : repCoins P.scope.table.S.m P.scope.table.S.kLog P.scope.table.sch
      (2 * P.scope.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (first : Message) :
    Simulates (runAt s first) (Accepted s) (P.scope.table.game H512 enc512 leaf512) (·.accepted = true)
      (P.scope.table.openings H512 enc512 leaf512) :=
  FlockArgument.simulates s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs first hplan
    (recordReads hgood P.tables) P.hm96 (tapesDecode P.scope P.hm96 P.retain)

open Classical in
/-- **Knowledge soundness at Core's run, from the executable's accepts.** An extractor fixed before the prover
reruns Core's run `reruns ≥ 1` times, and for every prover the run is accepted while the extractor's answer is
no witness of `tb.statement l` with probability at most `ε_know(σ, reruns)`, at the table strategy that follows
the prover; for a printable sample and a plan that is the game's coins (`hplan`). -/
theorem knowledge_sound
    (hplan : repCoins P.scope.table.S.m P.scope.table.S.kLog P.scope.table.sch
      (2 * P.scope.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (first : Message) (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ extract : (Fin reruns → Live s) →
        Security.Extractor (Live s) (Except String History) (tb.statement l).Witness,
      (∀ seed oracle, (extract seed).reruns oracle = reruns) ∧ ∀ prover : Rounds.Reply Ask,
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            Accepted s (runAt s first prover r.1) ∧
              ¬∃ wit, (extract r.2).extract (fun ω => runAt s first prover ω) = some wit ∧
                (tb.statement l).Holds Op.eval wit) ≤
          P.scope.table.knowledgeError H512 enc512 leaf512
            (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs prover first hplan).strategy reruns := by
  obtain ⟨salt, hopen⟩ := P.opens
  exact knowledge_sound_at_setting P.scope first hplan hgood P.tables P.hm96 P.retain P.placed l salt hopen
    reruns hK

open Classical in
/-- **Knowledge soundness at Core's run, one extractor for every first message**, as Core's
`Security.KnowledgeSound` for the executable's statement: the verifier's first message is the statement. -/
theorem knowledge_sound_family
    (hplan : repCoins P.scope.table.S.m P.scope.table.S.kLog P.scope.table.sch
      (2 * P.scope.table.S.regions.length + 2) = s.schedule.plan)
    (hgood : Claims.Json.Good s.sample) (reruns : ℕ) (hK : 1 ≤ reruns) :
    Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
      (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
      (fun Pv (c : Message → Live s) first => runAt s first (Pv first) (c first))
      (fun _ run => Accepted s run)
      (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
      (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
              @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
          P.scope.table.knowledgeError H512 enc512 leaf512
            (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs (Pv first) first hplan).strategy
            reruns) := by
  obtain ⟨salt, hopen⟩ := P.opens
  exact knowledge_sound_family_at_setting P.scope hplan hgood P.tables P.hm96 P.retain _
    (P.placed.witness l salt) (fun _ hz => P.placed.holds l salt hopen hz) reruns hK

end Premises

/-- **The premises of a setting `Session.setting` builds**, at the plain profile's tag class: its statement,
schedule and levels exist, and every table and ports the executable accepts of the statement give `Premises`. -/
theorem premises_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext := by
  obtain ⟨t, sch, hs, hf, hp, hw⟩ := setting_schedule h
  obtain ⟨l₀, l₁, rest, hl⟩ := fast100_levels hf
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl' =>
    ⟨hT, hc, hs, hp.trans (plain_linkLayout hT.hidden hT.hm96 hc hs).2.1, hw, hf, hl, htab, hl'⟩⟩

/-- **A subset sample the executable writes is a printable value.** -/
theorem good_subset (n : ℕ) (ids : Array ℕ) : Claims.Json.Good (Verity.Flock.Plain.subset n ids) := by
  refine FlockComplete.JsonRT.good_mkObj (by simp) ?_
  intro p hp
  simp only [List.mem_cons, List.mem_nil_iff, or_false] at hp
  rcases hp with rfl | rfl | rfl | rfl
  · exact FlockComplete.JsonRT.good_toJson _
  · exact .str _
  · exact FlockComplete.JsonRT.good_toJson _
  · refine FlockComplete.JsonRT.good_arr_of fun x hx => ?_
    obtain ⟨k, -, rfl⟩ := Array.mem_map.1 hx
    exact FlockComplete.JsonRT.good_toJson k

/-- **Soundness of the executable verifier at Core's run.** Hypotheses, all of them: `Session.setting` built
the setting `s` from a profile and a sample (`h`); the profile's tags are the plain circuit profile's class
(`hT`: hidden outputs, `hm96` rows under `hm96-sha512/v1` leaves, untyped, flat, retained rounds; `Tags.circuit`
is one) and it has one table (`hc`); the sample is a printable JSON value (`hgood`): a sample `Plain.subset` writes is
one (`good_subset`), and for any other it is the caller's obligation, since `Session.setting` takes any sample
and refuses none for its form; `Statement.table` returned `tb` on the statement `t` the setup returned,
and `Table.ports` returned `l` on it. Then for every prover and every first message of the verifier, if no
witness satisfies the executable's statement `tb.statement l`, Core's run of the rounds is accepted with
probability at most the table game's `soundError` at the strategy the prover gives (`Premises.strategy`),
over the uniform live coins. `Table/Numbers.lean` bounds that error's terms at the schedule's parameters. No
hypothesis is about the circuit, a hash or a codec. -/
theorem sound_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (accepts s prover first) ≤
              P.scope.table.soundError H512 enc512 leaf512 (P.strategy prover first) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, fun prover first hno =>
    (hP tb l htab hl).sound hgood prover first hno⟩⟩

/-- Setup reads a sample only rebuilt, so the rebuilt sample sets up the same statement. -/
theorem setup_norm (p : Verity.Flock.Plain.Profile) (sample : Lean.Json) :
    Verity.Flock.Plain.setup p (_root_.Flock.norm sample) = Verity.Flock.Plain.setup p sample := by
  unfold Verity.Flock.Plain.setup
  rw [FlockDeploy.norm_norm]

/-- **The setting of the rebuilt sample** is the setting of the sample, holding the rebuilt sample. -/
theorem setting_norm {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) :
    setting p (_root_.Flock.norm sample) bound = .ok { s with sample := _root_.Flock.norm sample } := by
  have key : setting p (_root_.Flock.norm sample) bound =
      (setting p sample bound).map fun s => { s with sample := _root_.Flock.norm sample } := by
    unfold setting
    rw [setup_norm]
    rcases Verity.Flock.Plain.setup p sample with e | ⟨spec, t⟩
    · rfl
    · simp only [bind, Except.bind, Except.map]
      rcases hp : _root_.Flock.JsonParse.parse spec.hello with e | hello
      · rfl
      · simp only
        rcases hr : _root_.Flock.RecVStar.repRounds t.m t.c.kLog (2 + spec.points * t.regions.size) with
          _ | r <;> rfl
  rw [key, h]
  rfl

/-- **A rebuilt sample that decodes as a subset sample is a printable value.** With `setting_norm`, it gives
`knowledge_sound_of_setting` and `instance_of_setting` at the setting of the rebuilt sample with no hypothesis
on the sample's form, as `sound_of_subset_setting` states for soundness. -/
theorem good_norm_of_subset {sample : Lean.Json} {D : _root_.Flock.Draw.UnitSample} {k : ℕ}
    (hD : _root_.Flock.Draw.UnitSample.ofJson (_root_.Flock.norm sample) = .ok D)
    (hk : D.samplingDesign = .subset k) : Claims.Json.Good (_root_.Flock.norm sample) :=
  FlockComplete.JsonRT.good_subset (FlockDeploy.wf_norm sample) hD hk

/-- **Soundness at the rebuilt sample, for a sample that decodes as a subset.** Where `Session.setting` accepts
a sample whose rebuilt value decodes as a subset sample, the setting it builds of the rebuilt sample is `s`
holding that value, and `sound_of_setting` holds of it with no hypothesis on the sample's form: a rebuilt
value is well formed, and a well-formed value that decodes as a subset sample is printable. -/
theorem sound_of_subset_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) {D : _root_.Flock.Draw.UnitSample} {k : ℕ}
    (hD : _root_.Flock.Draw.UnitSample.ofJson (_root_.Flock.norm sample) = .ok D)
    (hk : D.samplingDesign = .subset k) :
    let s' : Setting := { s with sample := _root_.Flock.norm sample }
    setting p (_root_.Flock.norm sample) bound = .ok s' ∧
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s'.profile s'.sample = .ok (s'.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s' t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (prover : Rounds.Reply Ask) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (accepts s' prover first) ≤
              P.scope.table.soundError H512 enc512 leaf512 (P.strategy prover first) :=
  ⟨setting_norm h, sound_of_setting (setting_norm h) hT hc
    (good_norm_of_subset hD hk)⟩

open Classical in
/-- **Knowledge soundness of the executable verifier at Core's run.** Hypotheses, all of them: `Session.setting`
built the setting `s` (`h`); the profile's tags are the plain circuit profile's class (`hT`) with one table
(`hc`); the sample is a printable JSON value (`hgood`; `good_subset` for a sample `Plain.subset` writes);
`Statement.table` returned `tb` on the statement the setup returned, and `Table.ports` returned `l` on it; the
game's coins are the executable's drawing rounds (`PlanAgrees`, decidable; `planAgrees_25_22_8` at 25, 22, 8);
and `reruns ≥ 1`. Then, as Core's `Security.KnowledgeSound` with the verifier's first message as the statement:
one extractor, fixed before the prover, reruns Core's run `reruns` times, and at every first message the run is
accepted while the extractor's answer is no witness of `tb.statement l` with probability at most the table
game's `knowledgeError` at the strategy that follows the prover (`tablePlay`). No hypothesis is about the
circuit, a hash, a codec or a simulation. -/
theorem knowledge_sound_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            Security.KnowledgeSound (Statement := Message) (Prover := Message → Rounds.Reply Ask)
              (Seed := Message → Fin reruns → Live s) (fun _ wit => (tb.statement l).Holds Op.eval wit) id
              (fun Pv (c : Message → Live s) first => runAt s first (Pv first) (c first))
              (fun _ run => Accepted s run)
              (fun Ex => ∀ x seed oracle, (Ex x seed).reruns oracle = reruns)
              (fun Pv first ev => ∀ (c₀ : Message → Live s) (s₀ : Message → Fin reruns → Live s),
                Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
                    ev (@Function.update _ _ (Classical.decEq _) c₀ first r.1,
                      @Function.update _ _ (Classical.decEq _) s₀ first r.2)) ≤
                  P.scope.table.knowledgeError H512 enc512 leaf512
                    (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs (Pv first) first
                      (P.scope.plan_of_setting h ha)).strategy reruns) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, fun ha reruns hK =>
    (hP tb l htab hl).knowledge_sound_family ((hP tb l htab hl).scope.plan_of_setting h ha) hgood reruns hK⟩⟩


/-- **Every field `Instance` asks of one selected statement, on Flock's side**, for a setting `Session.setting`
builds: the scope (`P.scope`), the executable's table placed in its statement (`P.placed`), salt addresses under
which the rows open, and that Core's runs at any first message are plays of the table's game. -/
theorem instance_of_setting {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          (∃ salt, RowsOpen P.placed l salt) ∧
          (PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2) →
            ∀ first : Message, Nonempty (Simulates (runAt s first) (Accepted s)
              (P.scope.table.game H512 enc512 leaf512) (·.accepted = true)
              (P.scope.table.openings H512 enc512 leaf512))) := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := premises_of_setting h hT hc
  exact ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ⟨hP tb l htab hl, (hP tb l htab hl).opens,
    fun ha first => ⟨(hP tb l htab hl).simulates ((hP tb l htab hl).scope.plan_of_setting h ha) hgood first⟩⟩⟩

end FlockArgument
