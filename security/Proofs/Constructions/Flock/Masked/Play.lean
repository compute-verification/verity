module

public import Proofs.Constructions.Flock.Masked.Headline
public import Proofs.Constructions.Flock.Masked.PlayComplete

/-!
# Masked Flock on Core's execution

Soundness and knowledge soundness of masked Flock with the run Core's `play` of the masked session's graph, each a
probability over the live coins; completeness is `Masked/PlayComplete.lean`'s. The map is `Constructions/Flock.lean`.
-/

@[expose] public section

namespace FlockArgument.Masked

section Sound

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message History)

variable {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}

/-- Soundness of masked Flock on Core's execution: on a statement with no witness, the execution against any prover
returns the verdict one with probability at most the masked knowledge error at `strategyZk`, over the live coins. -/
theorem sound_of_masked_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (σ : Rounds.Execution.Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s =>
                    (playAtWith Verity.Flock.Masked.ops s first σ ω).1 () = some [true]) ≤
                  knowledgeError execArith hs512 y.table K
                    (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns σ)) first) := by
  obtain ⟨t, hs, y, hy, hM, hM1, hS, sound⟩ := sound_of_masked_setting_numbered (n := n) h hT hc hgood
  refine ⟨t, hs, y, hy, hM, hM1, hS, fun tb l htab hl σ first hno K hK => ?_⟩
  simp only [playAtWith_accepts]
  exact sound tb l htab hl _ first hno K hK

/-- Knowledge soundness of masked Flock on Core's execution: for any prover, a probability over the live coins and the
reruns', with the error at `strategyZk`. The extractor reruns `play` and reads each run's log. -/
theorem knowledge_sound_of_masked_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ reruns : ℕ, 1 ≤ reruns →
              RerunKnowledge (playAtWith Verity.Flock.Masked.ops s) (fun run => run.1 () = some [true])
                ((tb.statement l).Holds Op.eval) reruns fun Pv first => knowledgeError execArith hs512 y.table reruns
                  (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns (Pv first))) first) := by
  obtain ⟨t, hs, y, hy, hM, hM1, hS, know⟩ := knowledge_sound_of_masked_setting_numbered (n := n) h hT hc hgood
  exact ⟨t, hs, y, hy, hM, hM1, hS, fun tb l htab hl reruns hK =>
    knowledge_play Verity.Flock.Masked.ops (know tb l htab hl reruns hK)⟩

end Sound

end FlockArgument.Masked
