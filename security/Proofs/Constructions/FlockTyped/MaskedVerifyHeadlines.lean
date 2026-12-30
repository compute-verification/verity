import Proofs.Constructions.FlockTyped.MaskedVerifyEntry
import Proofs.Constructions.FlockTyped.VerifyHeadlines
import Proofs.Constructions.Flock.Masked.PlayZk

/-! **The masked headlines with the new masked verifier deciding** (`masked_play`): the masked profile's operations with
the new entry point as their verifier (`maskedOps`) play every interaction as the deployed ones at a covered profile, so
completeness, soundness, knowledge soundness and special honest-verifier zero knowledge of the masked session hold of its
runs. Each statement is its original's with that verifier, and takes two hypotheses more: the profile is not wide-leaf
(`hn`), and `pieces`, the four comparisons of the deployed front and opening with the typed ones (`MaskedPieces`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open FlockArgument FlockArgument.Masked Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine
  FlockSoundness.Model FlockSoundness.Discharge FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink
  FlockSoundness.Discharge.ZkExec FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed
  FlockSoundness.Discharge.ZkEveryCoin Verity.Game
open FlockDeploy (sha512)
open Rounds (Message)
open Rounds.Execution (Strategy)
open scoped ENNReal

/-- The masked profile's operations, with the new entry point as the verifier. -/
def maskedOps : Verity.Flock.Argument.Ops := { Verity.Flock.Masked.ops with verify := maskedVerify }

/-- **A run with the new masked decision is a run of masked Flock's graph**, at a covered profile. -/
theorem masked_play (pieces : ∀ st h wf, Deployed.MaskedPieces st h wf) (s : Setting) (covered : MaskedCovered s.profile) :
    playAtWith maskedOps s = playAtWith Verity.Flock.Masked.ops s :=
  play_congr Verity.Flock.Masked.ops maskedOps s fun text proofs =>
    maskedVerify_isOk pieces s.profile s.sample text proofs covered

variable (pieces : ∀ st h wf, Deployed.MaskedPieces st h wf) {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json}
  {bound : ℕ} {s : Setting}
include pieces

/-- **Completeness of masked Flock with the new verifier deciding** (`complete_of_masked_fitted_play`).
On the setting: `h` (it is built, its proof frames of the circuit's length) and `hV` (the verifier's checks past setup
pass). On the profile: `hT`, `hc`, `hn` (`MaskedCovered`). Comparisons with the deployed code: `pieces`. Nothing
cryptographic. -/
theorem masked_complete_of_fitted_play (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hn : s.profile.files.tags.wideLeaf = false)
    (hV : ServedZk s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × FlockComplete.TapeZk,
          1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
            (playAtWith maskedOps s first (Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  rw [masked_play pieces s ⟨hT, hc, hn⟩]
  exact complete_of_masked_fitted_play h hT hc hV

/-- **Soundness of masked Flock with the new verifier deciding** (`sound_of_masked_setting_play`).
On the setting: `h` (it is built) and `hgood` (the sample is a printable JSON value, its numbers integers). On the
profile: `hT`, `hc`, `hn` (`MaskedCovered`). Comparisons with the deployed code: `pieces`. No cryptographic hypothesis:
the hash's collisions are a term of the bound, the probability that finders built from the prover find one. -/
theorem masked_sound_of_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hn : s.profile.files.tags.wideLeaf = false)
    (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, FlockArgument.Masked.MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Verity.Flock.Argument.Table) (l : Security.Ports tb.circuit.Gate 1024),
            Verity.Flock.Argument.table t = .ok tb → tb.ports = .ok l →
            ∀ (σ : Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                Claims.Pr (fun ω : Live s => (playAtWith maskedOps s first σ ω).1 () = some [true]) ≤
                  knowledgeError execArith hs512 y.table K
                    (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns σ)) first) := by
  rw [masked_play pieces s ⟨hT, hc, hn⟩]
  exact sound_of_masked_setting_play h hT hc hgood

/-- **Knowledge soundness of masked Flock with the new verifier deciding** (`knowledge_sound_of_masked_setting_play`).
Its hypotheses, by kind, are soundness's, and the hash's collisions are again a term of the bound. -/
theorem masked_knowledge_sound_of_setting_play (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hn : s.profile.files.tags.wideLeaf = false)
    (hgood : Claims.Json.Good s.sample) :
    ∃ t, ∃ hsu : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t),
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample),
        ∃ hy : y.x.st = t, FlockArgument.Masked.MaskSlot t ∧ y.table.M1 ∧ ∃ hS : (∃ hwf : StmtWF t, y.table.S = stmtOf t hwf (regionsOf t)),
          ∀ (tb : Verity.Flock.Argument.Table) (l : Security.Ports tb.circuit.Gate 1024),
            Verity.Flock.Argument.table t = .ok tb → tb.ports = .ok l → ∀ reruns : ℕ, 1 ≤ reruns →
              RerunKnowledge (playAtWith maskedOps s) (fun run => run.1 () = some [true])
                ((tb.statement l).Holds Op.eval) reruns fun Pv first => knowledgeError execArith hs512 y.table reruns
                  (strategyZk h hT hc hgood hsu y hy hS (numbered (remembered s.schedule.turns (Pv first))) first) := by
  rw [masked_play pieces s ⟨hT, hc, hn⟩]
  exact knowledge_sound_of_masked_setting_play h hT hc hgood

/-- **Special honest-verifier zero knowledge of masked Flock with the new verifier deciding**
    (`shvzk_of_masked_fitted_play`): the view is every turn's result of the run with the new decision.
On the setting: `h` (it is built, its proof frames of the circuit's length). On the profile: `hT`, `hc`, `hn`
(`MaskedCovered`). Comparisons with the deployed code: `pieces`. Cryptographic, in the conclusion: `Hm96Hiding`, that an hm96 leaf hides up to δ. -/
theorem masked_shvzk_of_fitted_play (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hn : s.profile.files.tags.wideLeaf = false) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : FlockSoundness.Model.Witness (tabZk y.table t).S.m,
        ShvzkWithin t windowZk (fun w ρ => Strategy.last (honestArgsZk sha512 s t w ρ))
          (fun σ first ω => Rounds.Execution.results (playAtWith maskedOps s first σ ω).2)
          (fun u => messagesOf <$> simZk (readingZk s t y.table) w0 u) (2 * (nPreZk t : ℝ≥0∞) * δ) := by
  rw [masked_play pieces s ⟨hT, hc, hn⟩]
  exact shvzk_of_masked_fitted_play h hT hc

end Constructions.FlockTyped
