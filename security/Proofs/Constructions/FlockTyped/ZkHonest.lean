import Proofs.Constructions.FlockTyped.ZkLevels

/-! The honest masked prover's answer against `assemble` of the core's real view: the inner argument's τ is the core's
⟨λ, μ⟩ (`padDot_core`) and its Y the core's Y₁ ‖ Y₂ (`zipWith_core`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

section inner
variable {F : Type} [Field F] (S : Constraints)

/-- **τ in the core's order**: ⟨a, μ⟩ over the deployed pads is Σ_i a(i)·μ(i) over the core's. -/
theorem padDot_core (a : Fin (padCount S) → F) (μ : FlockSoundness.ZK.PadIdx (exposedCount S) → F) :
    padDot a (List.ofFn fun j => μ (toPadIdx S j)) = ∑ i, a ⟨padNat S i, padNat_lt S i⟩ * μ i := by
  simp only [padDot]
  rw [foldr_finRange]
  rw [← (padEquiv S).sum_comp]
  refine Finset.sum_congr rfl fun i _ => ?_
  have li : toPadIdx S ⟨padNat S i, padNat_lt S i⟩ = i := (padEquiv S).left_inv i
  show a ⟨padNat S i, padNat_lt S i⟩ * (List.ofFn fun j => μ (toPadIdx S j)).getD (padNat S i) 0 = _
  rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn]
  simp [padNat_lt S i, li]

/-- **Y in the core's order**: the pads and their padding plus β times the mask and its. -/
theorem zipWith_core (h μ : Fin (padCount S) → F) (hPad μPad : Fin innerPadding → F) (β : F) :
    List.zipWith (fun u v => u + β * v) (withPadding h hPad) (withPadding μ μPad) =
      List.ofFn (fun i => h i + β * μ i) ++ List.ofFn fun j => hPad j + β * μPad j := by
  have z : ∀ {k : ℕ} (u v : Fin k → F), List.zipWith (fun u v => u + β * v) (List.ofFn u) (List.ofFn v) =
      List.ofFn fun i => u i + β * v i := fun u v => by
    apply List.ext_getElem
    · rw [List.length_zipWith, List.length_ofFn, List.length_ofFn, List.length_ofFn, Nat.min_self]
    · intro n h₁ h₂
      rw [List.getElem_zipWith, List.getElem_ofFn, List.getElem_ofFn, List.getElem_ofFn]
  rw [withPadding, withPadding, List.zipWith_append (by rw [List.length_ofFn, List.length_ofFn]), z, z]

end inner

end Constructions.FlockTyped
