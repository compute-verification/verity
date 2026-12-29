import Proofs.Constructions.Flock.Masked.Headline
import Proofs.Constructions.Flock.Masked.Accepts
import Proofs.Constructions.Flock.Complete.Play

/-!
# Masked Flock on Core's execution

Soundness, knowledge soundness and completeness of masked Flock with the run Core's `play` of the masked session's
graph, each a probability over the live coins. The map is `Constructions/Flock.lean`.
-/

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

section Complete

open Verity Verity.Flock Verity.Flock.Argument FlockArgument
open FlockDeploy (sha512)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The honest masked prover as a function of the messages delivered to its turn, whose number is the turn's
position. -/
noncomputable def honestArgsZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt)
    (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (xs : List Message) : Option Message :=
  match honestReplyZkR H s t w ρ xs.length ⟨"prover", [], .none, fun _ _ => none, false⟩ xs with
  | .ok y => y
  | .error _ => none

/-- `honestArgsZk` sends what `honestReplyZkR` replies at the turn whose position is the number of messages. -/
theorem honestArgsZk_reply (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (r : Rounds.Round Ask) (xs : List Message) :
    honestReplyZkR H s t w ρ xs.length r xs = .ok (honestArgsZk H s t w ρ xs) := by
  unfold honestArgsZk honestReplyZkR
  split_ifs <;> rfl

/-- The numbered masked run against the honest prover read from its arguments is the run against `honestReplyZkR`. -/
theorem runAt_honestZk (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (first : Message) (ω : Live s) :
    runAtWith Verity.Flock.Masked.ops s first (numbered (honestArgsZk H s t w ρ)) ω =
      runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR H s t w ρ) ω :=
  runAtWith_args _ s first ω (honestArgsZk_reply H w ρ)

/-- Completeness of masked Flock on Core's execution, within `δZk t` over the live coins, on every witness that
satisfies the statement and at every tape. -/
theorem complete_of_masked_fitted_play {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × FlockComplete.TapeZk,
          1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
            (playAtWith Verity.Flock.Masked.ops s first
              (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  obtain ⟨t, hs, hC⟩ := complete_of_masked_fitted h hT hc hV
  exact ⟨t, hs, fun first hfirst => (hC first hfirst).play (honestArgsZk_reply sha512)⟩

end Complete

end FlockArgument.Masked
