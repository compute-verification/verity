module

public import constructions.FlockTyped.Values
public import Proofs.Constructions.FlockTyped.Algebra.Lists
public import Mathlib.Algebra.CharP.Two
public import Mathlib.Tactic.LinearCombination

/-! The equality weights eq(p, u) (`eqAt`): a product over the point's coordinates, split at the lowest, at the top one
and between any two, and summing to one over the cube. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {R : Type} [CommRing R]

theorem eqAt_prod {k : ℕ} (p : Fin k → R) (u : ℕ) :
    eqAt p u = ∏ j, (if u.testBit j.val then p j else 1 + p j) := by
  rw [eqAt, foldl_mul_eq, one_mul, Fin.prod_univ_def]

theorem eqAt_none {k : ℕ} (hk : k = 0) (p : Fin k → R) (u : ℕ) : eqAt p u = 1 := by
  subst hk
  simp [eqAt_prod]

/-- The lowest coordinate of a point, at the even entry 2i and the odd one 2i + 1. -/
theorem eqAt_low {n : ℕ} (x : Fin (n + 1) → R) (i : ℕ) :
    eqAt x (2 * i) = (1 + x 0) * eqAt (fun k => x k.succ) i ∧
      eqAt x (2 * i + 1) = x 0 * eqAt (fun k => x k.succ) i := by
  have split : ∀ u, eqAt x u = (if u.testBit 0 then x 0 else 1 + x 0) * eqAt (fun k => x k.succ) (u / 2) := fun u => by
    simp only [eqAt_prod, Fin.prod_univ_succ, Fin.val_zero, Fin.val_succ, Nat.testBit_succ]
    rfl
  rw [split, split]
  have h0 : (2 * i).testBit 0 = false := by simp [Nat.testBit_zero]
  have h1 : (2 * i + 1).testBit 0 = true := by simp [Nat.testBit_zero]
  rw [h0, h1, show 2 * i / 2 = i by omega, show (2 * i + 1) / 2 = i by omega]
  exact ⟨by simp, by simp⟩

/-- The lowest coordinate of a point on t + 1 = k coordinates, at the entry 2y + b. -/
theorem eqAt_two (k t : ℕ) (ht : t + 1 = k) (q : Fin k → R) (y b : ℕ) (hb : b < 2) :
    eqAt q (2 * y + b) = (if b = 1 then q ⟨0, by omega⟩ else 1 + q ⟨0, by omega⟩) *
      eqAt (fun j : Fin t => q ⟨j.val + 1, by omega⟩) y := by
  subst ht
  obtain rfl | rfl : b = 0 ∨ b = 1 := by omega
  · exact (eqAt_low q y).1
  · exact (eqAt_low q y).2

/-- The top coordinate of a point, below 2^k and from 2^k. -/
theorem eqAt_top {k : ℕ} (p : Fin (k + 1) → R) {u : ℕ} (hu : u < 2 ^ k) :
    eqAt p u = eqAt (fun j => p j.castSucc) u * (1 + p (Fin.last k)) ∧
      eqAt p (2 ^ k + u) = eqAt (fun j => p j.castSucc) u * p (Fin.last k) := by
  simp only [eqAt_prod, Fin.prod_univ_castSucc, Fin.val_castSucc, Fin.val_last, Nat.testBit_lt_two_pow hu,
    Nat.testBit_two_pow_add_eq, Bool.not_false, Nat.testBit_two_pow_add_gt (Fin.isLt _)]
  simp

/-- A point on a + b coordinates, at u + 2^a·o with u below 2^a, is its first a coordinates at u times the rest at o. -/
theorem eqAt_add {k a b : ℕ} (hk : k = a + b) (p : Fin k → R) {u : ℕ} (hu : u < 2 ^ a) (o : ℕ) :
    eqAt p (u + 2 ^ a * o) =
      eqAt (fun j : Fin a => p ⟨j.val, by omega⟩) u * eqAt (fun j : Fin b => p ⟨a + j.val, by omega⟩) o := by
  subst hk
  have low : ∀ j : Fin a, (u + 2 ^ a * o).testBit j.val = u.testBit j.val := fun j => by
    have h := Nat.testBit_mod_two_pow (u + 2 ^ a * o) a j.val
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hu] at h
    simp [j.isLt] at h
    exact h.symm
  have high : ∀ j : Fin b, (u + 2 ^ a * o).testBit (a + j.val) = o.testBit j.val := fun j => by
    rw [show a + j.val = j.val + a by omega, ← Nat.testBit_div_two_pow, Nat.add_mul_div_left _ _ (Nat.two_pow_pos a),
      Nat.div_eq_of_lt hu, Nat.zero_add]
  rw [eqAt_prod, Fin.prod_univ_add, eqAt_prod, eqAt_prod]
  simp only [Fin.val_castAdd, Fin.val_natAdd, low, high]
  rfl

/-- The six skip coordinates and the rest of a point combine into eq at the whole point. -/
theorem eqAt_six (k t : ℕ) (ht : 6 + t = k) (q : Fin k → R) (c : ℕ) :
    eqAt (fun j : Fin 6 => q ⟨j.val, by omega⟩) (c % 64) * eqAt (fun j : Fin t => q ⟨6 + j.val, by omega⟩) (c / 64) =
      eqAt q c :=
  ((eqAt_add ht.symm q (Nat.mod_lt c (by decide : 0 < 2 ^ 6)) (c / 64)).symm).trans
    (congrArg (eqAt q) (Nat.mod_add_div c 64))

/-- The equality weights sum to one over the cube. -/
theorem eqAt_sum [CharP R 2] : ∀ (k : ℕ) (p : Fin k → R), ∑ o ∈ range (2 ^ k), eqAt p o = 1
  | 0, p => by simp [eqAt_prod]
  | k + 1, p => by
    have two : (2 : R) = 0 := CharP.cast_eq_zero R 2
    rw [pow_succ, mul_two, Finset.sum_range_add]
    rw [Finset.sum_congr rfl fun o h => (eqAt_top p (Finset.mem_range.mp h)).1,
      Finset.sum_congr rfl fun o h => (eqAt_top p (Finset.mem_range.mp h)).2, ← Finset.sum_mul, ← Finset.sum_mul,
      eqAt_sum k]
    linear_combination (p (Fin.last k)) * two

end Constructions.FlockTyped
