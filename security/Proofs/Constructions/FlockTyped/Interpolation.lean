module

public import constructions.FlockTyped.LincheckSkip
public import Mathlib.LinearAlgebra.Lagrange

/-! The two scans in interpolation multiply all factors except the
selected node. This works at a node as well as off the grid. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Linear
variable {E : Type} [CommSemiring E]

theorem before_prod {n : Nat} (v : Fin n → E) (x p : E) (i : Fin n) :
    before v x p i = p * ∏ j, if j < i then (x + v j) else 1 := by
  induction n generalizing p with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp; rfl
    | succ i =>
      rw [Fin.prod_univ_succ]
      change before (fun j => v j.succ) x (p * (x + v 0)) i = _
      rw [ih]
      simp [mul_assoc]

theorem weights_prod {n : Nat} (v : Fin n → E) (scale x : E) (i : Fin n) :
    weights v scale 1 x i = scale * ∏ j ∈ Finset.univ.erase i, (x + v j) := by
  rw [weights,before_prod,before_prod,one_mul,mul_assoc]
  congr 1
  rw [← Equiv.prod_comp (Fin.revPerm : Equiv.Perm (Fin n)) (fun j =>
    if j < i.rev then x + (v ∘ Fin.rev) j else 1), ← Finset.prod_mul_distrib]
  simp only [Fin.revPerm_apply, Function.comp_apply, Fin.rev_rev, Fin.rev_lt_rev]
  refine Eq.trans (Finset.prod_erase _ (a := i) (f := fun j =>
    (if j < i then x + v j else 1) * if i < j then x + v j else 1) (by simp)).symm ?_
  refine Finset.prod_congr rfl fun j hj => ?_
  rcases lt_or_gt_of_ne (Finset.mem_erase.mp hj).1 with h | h
  · simp [h,not_lt_of_ge h.le]
  · simp [h,not_lt_of_ge h.le]

end Constructions.FlockTyped.Linear

namespace Constructions.FlockTyped
variable {F : Type} [Field F]

theorem lagrange_at {m : Nat} (n : Fin m → F) (hn : Function.Injective n) (s k : Fin m) :
    (Lagrange.basis Finset.univ n s).eval (n k) = if k = s then 1 else 0 := by
  have inj : Set.InjOn n (Finset.univ : Finset (Fin m)) := fun a _ b _ h => hn h
  by_cases h : k = s
  · subst h; simp only [↓reduceIte]; exact Lagrange.eval_basis_self inj (Finset.mem_univ k)
  · simp only [h, ↓reduceIte]; exact Lagrange.eval_basis_of_ne (Ne.symm h) (Finset.mem_univ k)

theorem lagrange_degree {m : Nat} (n : Fin m → F) (hn : Function.Injective n) (s : Fin m) :
    (Lagrange.basis Finset.univ n s).natDegree ≤ m - 1 := by
  rw [Lagrange.natDegree_basis (fun a _ b _ h => hn h) (Finset.mem_univ s)]; simp

end Constructions.FlockTyped
