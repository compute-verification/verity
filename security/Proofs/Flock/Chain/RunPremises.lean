import Proofs.Flock.Chain.RefineSound
import Proofs.Flock.Chain.RefineDecode
import Proofs.Flock.Chain.PlacedOutput
import Proofs.Flock.Chain.PlacedPlain

/-!
# What Core's run of one plain table takes, from the executable's accepts

`Premises s t tb l …` is what the executable accepted of a setting before any run: `Plain.setup`'s accept at
the plain circuit profile's tag class (`PlainTags`), `Statement.table`'s and `Table.ports`' accepts, the
setting's schedule and the statement's `fast100` levels, and the one condition of the circuit no accept gives
(`OutputsComputed`). From it: the setting's `Scope` (`Premises.scope`), `hm96-sha512/v1` leaves and retained
rounds, the executable's table placed in the scope's statement (`Premises.placed`) and its rows opening
(`Premises.opens`).

`Premises.sound` and `Premises.knowledge_sound` are the two headlines at Core's run from these: soundness
takes `RecordReads` beside the premises, knowledge soundness a `Simulates`.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open _root_.Flock (SessionSpec MerkleScheme PT_LOCAL Tags)
open Rounds (Message History)

/-- **The tag class of the plain circuit profile**: an untyped, flat statement with hidden outputs, `hm96`
rows under `hm96-sha512/v1` leaves, whose session retains its rounds. `Tags.circuit` is one. -/
structure PlainTags (tags : Tags) : Prop where
  hidden : tags.hiddenOutputs = true
  hm96 : tags.hm96Rows = true
  leaf : tags.merkleLeaf = "hm96-sha512/v1"
  untyped : tags.typed = false
  flat : tags.isTmpl = false
  retain : tags.retainRounds = true

/-- **A setting `Session.setting` builds** holds `Plain.setup`'s accept on its profile and sample, and its
schedule has the session's points and width. -/
theorem setting_schedule {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) :
    (∃ t, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)) ∧
      s.schedule.points = s.spec.points ∧ s.schedule.mPts = s.spec.mPts := by
  unfold setting at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := except_bind_ok h
  obtain ⟨hello, -, h⟩ := except_bind_ok h
  split at h
  · obtain rfl := Except.ok.inj h
    exact ⟨⟨t, hs⟩, rfl, rfl⟩
  · cases h

/-- **What the executable accepted of a setting**, with what its run takes beside the accepts: the schedule's
two points of the session's width (`setting_schedule` with `plain_linkLayout`, for a setting
`Session.setting` builds), the statement's `fast100` schedule with
its levels named, and a unit that computes the words it returns. -/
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
  computed : OutputsComputed t.c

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
theorem opens : ∃ salt, RowsOpen P.placed l salt := P.accepted.opens P.ports P.computed

/-- **Soundness at Core's run, from the executable's accepts.** For every prover and every first message, over
the uniform live coins, Core's run is accepted while the executable's statement `tb.statement l` has no
witness with probability at most `ε_sound(σ)`, where the record reads back (`RecordReads`). -/
theorem sound (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (prover : Rounds.Reply Ask) (first : Message)
    (hread : RecordReads dg s w) (hno : ¬∃ wit, (tb.statement l).Holds Op.eval wit) :
    Claims.Pr (accepts s prover first) ≤
      P.scope.table.soundError H512 enc512 leaf512
        (P.scope.strategy dg w P.hm96 (tapesDecode P.scope P.hm96 P.retain) prover first) := by
  obtain ⟨salt, hopen⟩ := P.opens
  exact session_sound_table dg w P.scope P.hm96 (tapesDecode P.scope P.hm96 P.retain) prover first hread
    P.placed l salt hopen hno

open Classical in
/-- **Knowledge soundness at Core's run, from the executable's accepts.** Where Core's runs are plays of the
table's game (`Simulates`), an extractor fixed before the prover reruns Core's run `reruns ≥ 1` times, and for
every prover the run is accepted while the extractor's answer is no witness of `tb.statement l` with
probability at most `ε_know(σ, reruns)`. -/
theorem knowledge_sound (first : Message)
    (sim : Simulates (runAt s first) (Accepted s) (P.scope.table.game H512 enc512 leaf512) (·.accepted = true)
      (P.scope.table.openings H512 enc512 leaf512)) (reruns : ℕ) (hK : 1 ≤ reruns) :
    ∃ extract : (Fin reruns → Live s) →
        Security.Extractor (Live s) (Except String History) (tb.statement l).Witness,
      (∀ seed oracle, (extract seed).reruns oracle = reruns) ∧ ∀ prover : Rounds.Reply Ask,
        Claims.Pr (fun r : Live s × (Fin reruns → Live s) =>
            Accepted s (runAt s first prover r.1) ∧
              ¬∃ wit, (extract r.2).extract (fun ω => runAt s first prover ω) = some wit ∧
                (tb.statement l).Holds Op.eval wit) ≤
          P.scope.table.knowledgeError H512 enc512 leaf512 (sim.strategy prover) reruns := by
  obtain ⟨salt, hopen⟩ := P.opens
  exact knowledge_sound_at_run P.scope first P.placed l salt hopen sim reruns hK

end Premises

end FlockChain
