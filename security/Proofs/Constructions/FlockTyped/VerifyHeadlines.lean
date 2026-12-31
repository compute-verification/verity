module

public import Proofs.Constructions.FlockTyped.VerifyPlain
public import Proofs.Constructions.Flock.Complete.Play

/-! **The plain headlines with the typed verifier deciding** (`typed_play`): two verifiers that return verdicts on the
same sessions give the session's graph the same runs (`play_congr`), so at a profile whose tags are the covered form at
one table the plain profile's operations with the typed entry point as their verifier (`typedOps`) play as the deployed
ones, and completeness, soundness and knowledge soundness of the plain session hold of those runs
(`typed_complete_of_fitted_play`, `typed_sound_of_setting_play`, `typed_knowledge_sound_of_setting_play`), statements
otherwise verbatim. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open FlockArgument Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
  FlockSoundness.Discharge
open FlockDeploy (sha512)
open FlockComplete (Tape)
open Lean (Json)
open Rounds (Message)
open Rounds.Execution (Strategy)

theorem isOk_bind_congr {α β : Type} (x : _root_.Flock.V α) {f g : α → _root_.Flock.V β}
    (h : ∀ a, (f a).isOk = (g a).isOk) : (x >>= f).isOk = (x >>= g).isOk := by
  cases x
  · rfl
  · exact h _

/-! ## Two verifiers that accept the same sessions play alike -/

section congr
variable (o o' : Verity.Flock.Argument.Ops) (s : Setting)
  (same : ∀ text proofs, (o'.verify s.profile s.sample text proofs).isOk = (o.verify s.profile s.sample text proofs).isOk)
include same

theorem decision_congr (messages : List Rounds.Message) :
    (decisionWith o' s messages).isOk = (decisionWith o s messages).isOk := by
  unfold decisionWith
  cases bytes messages with
  | none => rfl
  | some m =>
    dsimp only
    split
    · exact isOk_bind_congr _ fun proofs => isOk_bind_congr _ fun text => same text proofs
    · rfl

theorem graph_congr : graphWith o' s = graphWith o s := by
  unfold graphWith
  congr 1
  funext ms
  exact decision_congr o o' s same ms

theorem play_congr : playAtWith o' s = playAtWith o s := by
  funext first σ ω
  unfold playAtWith
  rw [graph_congr o o' s same]

end congr

/-- The plain profile's operations, with the typed entry point as the verifier. -/
def typedOps : Verity.Flock.Argument.Ops := { Verity.Flock.Plain.ops with verify := verify }

/-- A run of the graph with the typed decision is a run of Flock's graph, at such a setting. -/
theorem typed_play (s : Setting) (covered : FlockTags s.profile.files.tags ∧ s.profile.files.count ≤ 1) :
    playAtWith typedOps s = playAt s :=
  play_congr Verity.Flock.Plain.ops typedOps s fun text proofs => verify_isOk s.profile s.sample text proofs covered

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **Completeness of Flock with the typed verifier deciding**: `complete_of_fitted_play` on the graph with the typed
    decision. -/
theorem typed_complete_of_fitted_play {p : Verity.Flock.Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hserved : Served s) :
    ∃ t, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × Tape,
            1 - 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128 ≤
              Claims.Pr (fun ω : Live s =>
                (playAtWith typedOps s first (Strategy.last (honestArgs sha512 s t w ρ)) ω).1 () = some [true])) := by
  rw [typed_play s ⟨hT, hc⟩]
  exact complete_of_fitted_play h hT hc hserved

/-- **Soundness of Flock with the typed verifier deciding**: `sound_of_setting_play` on the graph with the typed
    decision. -/
theorem typed_sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Verity.Flock.Argument.Table) (l : Security.Ports tb.circuit.Gate 1024), Verity.Flock.Argument.table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (σ : Strategy) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            Claims.Pr (fun ω : Live s => (playAtWith typedOps s first σ ω).1 () = some [true]) ≤
              P.scope.table.soundError H512 enc512 leaf512
                (P.strategy (numbered (remembered s.schedule.turns σ)) first) := by
  rw [typed_play s ⟨hT, hc⟩]
  exact sound_of_setting_play h hT hc hgood

/-- **Knowledge soundness of Flock with the typed verifier deciding**: `knowledge_sound_of_setting_play` on the graph
    with the typed decision. -/
theorem typed_knowledge_sound_of_setting_play {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ}
    {s : Setting} (h : setting p sample bound = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Verity.Flock.Argument.Table) (l : Security.Ports tb.circuit.Gate 1024), Verity.Flock.Argument.table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (ha : PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2))
            (reruns : ℕ), 1 ≤ reruns →
            RerunKnowledge (playAtWith typedOps s) (fun run => run.1 () = some [true]) ((tb.statement l).Holds Op.eval)
              reruns
              fun Pv first => P.scope.table.knowledgeError H512 enc512 leaf512
                (tablePlay s.spec.dg (recordWire s.spec.mPts) P.scope P.scope.roundMsgs
                  (numbered (remembered s.schedule.turns (Pv first))) first
                  (P.scope.plan_of_setting h ha)).strategy reruns := by
  rw [typed_play s ⟨hT, hc⟩]
  exact knowledge_sound_of_setting_play h hT hc hgood

end Constructions.FlockTyped
