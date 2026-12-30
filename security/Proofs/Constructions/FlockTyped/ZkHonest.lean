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

/-- Horner's rule: the code at x is Σ_i y_i·x^i. -/
theorem codeAt_ofFn : ∀ {n : ℕ} (v : Fin n → F) (x : F), codeAt (List.ofFn v) x = ∑ i, v i * x ^ i.val
  | 0, v, x => by simp [codeAt]
  | n + 1, v, x => by
    rw [List.ofFn_succ, show codeAt (v 0 :: List.ofFn fun i => v i.succ) x =
      codeAt (List.ofFn fun i => v i.succ) x * x + v 0 from rfl, codeAt_ofFn, Fin.sum_univ_succ, Finset.sum_mul]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ]
    rw [add_comm]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    ring

theorem codeAt_append : ∀ (l₁ l₂ : List F) (x : F), codeAt (l₁ ++ l₂) x = codeAt l₁ x + x ^ l₁.length * codeAt l₂ x
  | [], l₂, x => by simp [codeAt]
  | a :: l₁, l₂, x => by
    rw [List.cons_append, show codeAt (a :: (l₁ ++ l₂)) x = codeAt (l₁ ++ l₂) x * x + a from rfl, codeAt_append,
      show codeAt (a :: l₁) x = codeAt l₁ x * x + a from rfl, List.length_cons, pow_succ]
    ring

/-- **The pads code at the column whose point is x**, in the core's order: Σ_i x^i·h_i over the pads, then the
    padding's at x^(k + j). -/
theorem codeAt_core (h : Fin (padCount S) → F) (hPad : Fin innerPadding → F) (x : F)
    (hf : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (hh : ∀ j, h j = hf (toPadIdx S j)) :
    codeAt (withPadding h hPad) x =
      ∑ i, x ^ padNat S i * hf i + ∑ j, x ^ (padCount S + j.val) * hPad j := by
  rw [withPadding, codeAt_append, codeAt_ofFn, codeAt_ofFn, List.length_ofFn, Finset.mul_sum]
  congr 1
  · rw [← (padEquiv S).sum_comp]
    refine Finset.sum_congr rfl fun i _ => ?_
    have li : toPadIdx S ⟨padNat S i, padNat_lt S i⟩ = i := (padEquiv S).left_inv i
    show h ⟨padNat S i, padNat_lt S i⟩ * x ^ padNat S i = _
    rw [hh, li, mul_comm]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [pow_add]
    ring

end inner

end Constructions.FlockTyped
