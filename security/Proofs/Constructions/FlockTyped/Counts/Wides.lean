module

public import constructions.FlockTyped.OpeningHidden
public import Proofs.Constructions.FlockTyped.Counts.Vanishing
public import Mathlib.Tactic.LinearCombination

/-! The numbers of the opening's field with both words from a list (`wides`), and how many pairs of them are dependent
(`hits_dependent`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

/-- Every number of the opening's field. -/
def wides {E : Type} (elements : List E) : List (Wide E) := (Transfer.pairs elements elements).map fun p => ⟨p.1, p.2⟩

variable {F : Type} [Field F] [DecidableEq F] (elements : List F) (nodup : elements.Nodup)

include nodup in
/-- Both coordinates of a number of the opening's field are 0 on at most one of `wides`. -/
theorem hits_wide_zero : hits (wides elements) (fun a => a.c0 = 0 ∧ a.c1 = 0) ≤ 1 := by
  rw [wides, hits_map, Transfer.pairs, hits.rows]
  refine Nat.le_trans (sum_le (g := fun x => if x = 0 then 1 else 0) _ fun x _ => ?_) ?_
  · split_ifs with h
    · exact Nat.le_trans (hits.mono _ fun y h => h.2) (hits_value elements nodup 0)
    · exact Nat.le_of_eq (hits.zero _ fun y _ h' => h h'.1)
  · rw [sum_two (fun x => x = 0) _ 1 0 _ (fun x _ h => by simp [h]) fun x _ h => by simp [h]]
    simpa using hits_value elements nodup 0

include nodup in
/-- Given a nonzero first number, the pair is dependent at no more than |elements| of the second's. -/
theorem hits_dependent_given (a : Wide F) (nz : ¬ (a.c0 = 0 ∧ a.c1 = 0)) :
    hits (wides elements) (fun b => a.c0 * b.c1 + a.c1 * b.c0 = 0) ≤ elements.length := by
  rw [wides, hits_map, Transfer.pairs]
  by_cases h0 : a.c0 = 0
  · have h1 : a.c1 ≠ 0 := fun h => nz ⟨h0, h⟩
    rw [hits.columns]
    refine Nat.le_trans (sum_le (g := fun _ => 1) _ fun y _ => Nat.le_trans (hits.mono _ fun x h => ?_)
      (hits_affine elements nodup a.c1 (a.c0 * y) fun h => h1 h.1)) (by rw [sum_const, Nat.mul_one])
    simp only at h
    linear_combination h
  · rw [hits.rows]
    refine Nat.le_trans (sum_le (g := fun _ => 1) _ fun x _ => Nat.le_trans (hits.mono _ fun y h => ?_)
      (hits_affine elements nodup a.c0 (a.c1 * x) fun h => h0 h.1)) (by rw [sum_const, Nat.mul_one])
    simp only at h
    linear_combination h

include nodup in
/-- **The pair**: dependent on at most |elements| + 1 in |elements|² of the pairs of numbers of the opening's field. -/
theorem hits_dependent : hits (Transfer.pairs (wides elements) (wides elements)) (fun q => independent q = false) *
    elements.length ^ 2 ≤ (elements.length + 1) * (Transfer.pairs (wides elements) (wides elements)).length := by
  have lw : (wides elements).length = elements.length ^ 2 := by
    rw [wides, List.length_map, Transfer.pairs, length_product, pow_two]
  rw [Transfer.pairs, hits.rows, length_product, lw]
  have each : ∀ a, hits (wides elements) (fun b => independent (a, b) = false) ≤
      (if a.c0 = 0 ∧ a.c1 = 0 then elements.length ^ 2 else 0) + elements.length := fun a => by
    simp only [independent, Bool.not_eq_false', decide_eq_true_eq]
    split_ifs with h
    · rw [← lw]; exact Nat.le_add_right_of_le (by unfold hits; exact List.countP_le_length)
    · exact Nat.le_trans (hits_dependent_given elements nodup a h) (Nat.le_add_left _ _)
  refine Nat.le_trans (Nat.mul_le_mul_right _ (sum_le _ fun a _ => each a)) ?_
  rw [sum_add, sum_two (fun a : Wide F => a.c0 = 0 ∧ a.c1 = 0) _ (elements.length ^ 2) 0 _ (fun a _ h => by simp only [h, and_self, ite_true]) fun a _ h => by simp only [h, ite_false],
    sum_const, lw]
  have z := hits_wide_zero elements nodup
  calc (hits (wides elements) (fun a => a.c0 = 0 ∧ a.c1 = 0) * elements.length ^ 2 +
        hits (wides elements) (fun a => ¬(a.c0 = 0 ∧ a.c1 = 0)) * 0 + elements.length ^ 2 * elements.length) *
        elements.length ^ 2
      ≤ (1 * elements.length ^ 2 + 0 + elements.length ^ 2 * elements.length) * elements.length ^ 2 := by
        gcongr; simp
    _ = _ := by ring

end Constructions.FlockTyped
