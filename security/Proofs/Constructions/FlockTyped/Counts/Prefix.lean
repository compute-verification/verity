module

public import Proofs.Constructions.FlockTyped.Counts.Draws
import security.Proofs.Finite

/-! Count an event by separating exceptional prefixes from all other draws. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

/-- Separate an exceptional prefix from a test on the remaining draws.
The scale allows the second bound to be given without division. -/
theorem prefix_bound {A B : Type} (as : List A) (bs : List B) (P : A × B → Prop)
    (close : A → Prop) (a b scale : ℕ)
    (first : hits as (fun x => close x ∧ ∃ y, P (x, y)) ≤ a)
    (last : ∀ x, ¬ close x → hits bs (fun y => P (x, y)) * scale ≤ b) :
    hits (Transfer.pairs as bs) P * scale ≤
      a * bs.length * scale + as.length * b := by
  classical
  let early := fun x => close x ∧ ∃ y, P (x, y)
  refine (Nat.mul_le_mul_right scale (hits.split _ (b := fun w => early w.1)
    (c := fun w => ¬ close w.1 ∧ P w) ?_)).trans ?_
  · intro w hw
    by_cases h : close w.1
    · exact .inl ⟨h, _, hw⟩
    · exact .inr ⟨h, hw⟩
  rw [Nat.add_mul, Transfer.pairs, hits.rows, sum_hits_const as bs early, hits.rows]
  refine Nat.add_le_add (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ first)) ?_
  rw [Nat.mul_comm _ scale, ← sum_mul]
  refine (sum_le (g := fun _ => b) as ?_).trans_eq (sum_const as b)
  intro x _
  rw [Nat.mul_comm scale]
  by_cases h : close x
  · rw [hits.zero _ (fun _ _ e => e.1 h), zero_mul]; exact Nat.zero_le _
  · exact (Nat.mul_le_mul_right _ (hits.mono _ fun _ e => e.2)).trans (last x h)

end Constructions.FlockTyped
