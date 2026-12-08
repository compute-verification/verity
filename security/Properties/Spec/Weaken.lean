module

public import Properties.Spec.Sound

/-!
# A spec's soundness, weakened and joined

`SoundForMono`: a spec sound for `G₁` at `δ₁` is sound for every `G₂` that `G₁` gives at every `δ₂ ≥ δ₁`.
`SoundForAnd`: a spec sound for `G₁` at `δ₁` and for `G₂` at `δ₂` is sound for both at `δ₁ + δ₂`, the union bound.
-/

@[expose] public section

namespace Core.Spec

open scoped ENNReal

/-- **Soundness is monotone in the property and the error.** -/
def SoundForMono : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat)
    (G₁ G₂ : Run → Prop) (δ₁ δ₂ : ℝ≥0∞),
    (∀ run, G₁ run → G₂ run) → δ₁ ≤ δ₂ → S.SoundFor pp x device fuel G₁ δ₁ → S.SoundFor pp x device fuel G₂ δ₂

/-- **Two soundness bounds add**: sound for `G₁` at `δ₁` and for `G₂` at `δ₂`, a spec is sound for `G₁ ∧ G₂` at
`δ₁ + δ₂`. -/
def SoundForAnd : Prop :=
  ∀ (S : Spec) (pp : S.Params) (x : S.Statement) (device : Party → Nat → Device) (fuel : Nat)
    (G₁ G₂ : Run → Prop) (δ₁ δ₂ : ℝ≥0∞),
    S.SoundFor pp x device fuel G₁ δ₁ → S.SoundFor pp x device fuel G₂ δ₂ →
      S.SoundFor pp x device fuel (fun run => G₁ run ∧ G₂ run) (δ₁ + δ₂)

end Core.Spec
