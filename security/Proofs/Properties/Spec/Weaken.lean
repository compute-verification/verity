module

public import Properties.Spec.Sound
public import Proofs.Properties.Spec.Sound

/-!
# A spec's soundness, weakened and joined

`SoundForMono`: a spec sound for `G₁` at `δ₁` is sound for every `G₂` that `G₁` gives at every `δ₂ ≥ δ₁`.
`SoundForAnd`: a spec sound for `G₁` at `δ₁` and for `G₂` at `δ₂` is sound for both at `δ₁ + δ₂`, the union bound.

`soundForMono` is `Game.prob_mono` at a fixed prover, and `soundForAnd` the union bound `Game.prob_or_le` there.
-/

@[expose] public section

namespace Core.Spec

open Verity (Game)
open scoped ENNReal

/-- **Soundness is monotone in the property and the error.** -/
def SoundForMono : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat)
    (G₁ G₂ : Run → Prop) (δ₁ δ₂ : ℝ≥0∞),
    (∀ run, G₁ run → G₂ run) → δ₁ ≤ δ₂ → S.SoundFor pp x device fuel G₁ δ₁ → S.SoundFor pp x device fuel G₂ δ₂

/-- **Two soundness bounds add**: sound for `G₁` at `δ₁` and for `G₂` at `δ₂`, a spec is sound for `G₁ ∧ G₂` at
`δ₁ + δ₂`. -/
def SoundForAnd : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat)
    (G₁ G₂ : Run → Prop) (δ₁ δ₂ : ℝ≥0∞),
    S.SoundFor pp x device fuel G₁ δ₁ → S.SoundFor pp x device fuel G₂ δ₂ →
      S.SoundFor pp x device fuel (fun run => G₁ run ∧ G₂ run) (δ₁ + δ₂)

theorem soundForMono : SoundForMono := by
  intro S pp x device fuel G₁ G₂ δ₁ δ₂ hG hδ hS
  refine (soundFor_iff S pp x device fuel G₂ δ₂).mpr fun P => ?_
  refine le_trans (Verity.Game.prob_mono (q := fun run => run.bit = true ∧ ¬ G₁ run)
    (fun run h => ⟨h.1, fun h₁ => h.2 (hG run h₁)⟩) _ _) ?_
  exact ((soundFor_iff S pp x device fuel G₁ δ₁).mp hS P).trans hδ

theorem soundForAnd : SoundForAnd := by
  intro S pp x device fuel G₁ G₂ δ₁ δ₂ h₁ h₂
  refine (soundFor_iff S pp x device fuel _ _).mpr fun P => ?_
  refine le_trans (Verity.Game.prob_mono (q := fun run => (run.bit = true ∧ ¬ G₁ run) ∨ (run.bit = true ∧ ¬ G₂ run))
    (fun run h => ?_) _ _) ((Verity.Game.prob_or_le _ _ _ _).trans (add_le_add
      ((soundFor_iff S pp x device fuel G₁ δ₁).mp h₁ P) ((soundFor_iff S pp x device fuel G₂ δ₂).mp h₂ P)))
  by_cases hg : G₁ run
  · exact .inr ⟨h.1, fun hg₂ => h.2 ⟨hg, hg₂⟩⟩
  · exact .inl ⟨h.1, hg⟩

end Core.Spec
