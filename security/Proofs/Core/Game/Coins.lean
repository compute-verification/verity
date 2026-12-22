module

public import Definitions.Core.Game
public import Mathlib.Algebra.MvPolynomial.Degrees
import Mathlib.Algebra.MvPolynomial.SchwartzZippel
import Mathlib.Algebra.Polynomial.Degree.Operations
import Mathlib.Basic.ENNReal.Inv
import Proofs.Core.Game.Basic
import Proofs.Core.Game.Poly

/-!
# Uniform coin vectors

A uniform vector is a uniform head and an independent tail (`prCoin_cons`), so independent coordinates multiply
(`prCoin_forall_fin`); a nonzero linear form in one coin (`prCoin_linear_le`) or in a vector of coins
(`prCoin_batch_le`) vanishes with probability at most `1/|F|`.
-/

@[expose] public section

namespace Verity.Game

open scoped ENNReal

variable {F : Type} [Fintype F]

/-- A uniform vector on `Fin (n+1)` is a uniform head and an independent uniform tail. -/
theorem prCoin_cons {n : ℕ} (P : (Fin (n + 1) → F) → Prop) :
    prCoin P = avg (fun a : F => prCoin (fun v : Fin n → F => P (Fin.cons a v))) := by
  classical
  simp only [prCoin, avg]
  rw [← (Fin.consEquiv (fun _ => F)).sum_comp, Fintype.sum_prod_type]
  simp only [Finset.mul_sum, ← mul_assoc]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun v _ => ?_
  congr 1
  simp only [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow]
  rw [pow_succ', ENNReal.mul_inv (Or.inr (by simp)) (Or.inl (by simp))]

/-- Independent coordinates multiply. -/
theorem prCoin_forall_fin : ∀ (Q : ℕ) (E : Fin Q → F → Prop),
    prCoin (fun w : Fin Q → F => ∀ j, E j (w j)) = ∏ j, prCoin (E j)
  | 0, E => by
      classical
      simp only [Finset.univ_eq_empty, Finset.prod_empty, prCoin, avg]
      simp
  | Q + 1, E => by
      classical
      rw [prCoin_cons, Fin.prod_univ_succ]
      have hsplit : ∀ a : F, prCoin (fun v : Fin Q → F =>
          ∀ j : Fin (Q + 1), E j ((Fin.cons a v : Fin (Q + 1) → F) j)) =
          (if E 0 a then 1 else 0) * prCoin (fun v : Fin Q → F => ∀ j : Fin Q, E j.succ (v j)) := by
        intro a
        simp only [Fin.forall_fin_succ, Fin.cons_zero, Fin.cons_succ]
        by_cases ha : E 0 a
        · simp [ha]
        · simp [ha, prCoin, avg]
      simp_rw [hsplit, prCoin_forall_fin Q]
      rw [avg_mul_const]
      rfl

variable [Field F] [DecidableEq F]

/-- A nonzero linear form in one coin vanishes with probability at most `1/|F|`. -/
theorem prCoin_linear_le (a b : F) (ha : a ≠ 0) :
    prCoin (fun x : F => a * x + b = 0) ≤ 1 / Fintype.card F := by
  open Polynomial in
  have hP : (C a * X + C b : F[X]) ≠ 0 := by
    intro h
    have := congrArg (fun p => p.coeff 1) h
    simp only [coeff_add, coeff_C_mul_X, coeff_C, ite_true, one_ne_zero, ite_false, add_zero, coeff_zero] at this
    exact ha this
  open Polynomial in
  calc prCoin (fun x : F => a * x + b = 0)
      = prCoin (fun x : F => (C a * X + C b : F[X]).eval x = 0) := by simp
    _ ≤ ((C a * X + C b : F[X]).natDegree : ℝ≥0∞) / Fintype.card F := prCoin_eval_eq_zero_le _ hP
    _ ≤ 1 / Fintype.card F := by gcongr; exact_mod_cast natDegree_linear_le

/-- **A batch.** A nonzero linear form in uniform coins vanishes with probability at most `1/|F|`. -/
theorem prCoin_batch_le {n : ℕ} (d : Fin n → F) (k₀ : Fin n) (hd : d k₀ ≠ 0) :
    prCoin (fun γ : Fin n → F => ∑ k, γ k * d k = 0) ≤ 1 / Fintype.card F := by
  classical
  let Q : MvPolynomial (Fin n) F := ∑ k, MvPolynomial.C (d k) * MvPolynomial.X k
  have hevalQ : ∀ γ, MvPolynomial.eval γ Q = ∑ k, γ k * d k := fun γ => by
    simp only [Q, map_sum, map_mul, MvPolynomial.eval_C, MvPolynomial.eval_X, mul_comm]
  have hQ : Q ≠ 0 := by
    intro h0
    have := congrArg (MvPolynomial.eval (fun k => if k = k₀ then (1 : F) else 0)) h0
    rw [hevalQ, map_zero, Finset.sum_eq_single k₀ (fun k _ hk => by simp [hk]) (by simp)] at this
    simp at this
    exact hd this
  have hdeg : Q.totalDegree ≤ 1 := by
    refine (MvPolynomial.totalDegree_finsetSum _ _).trans (Finset.sup_le fun k _ => ?_)
    refine (MvPolynomial.totalDegree_mul _ _).trans ?_
    rw [MvPolynomial.totalDegree_C, MvPolynomial.totalDegree_X]
  calc prCoin (fun γ : Fin n → F => ∑ k, γ k * d k = 0)
      = prCoin (fun γ : Fin n → F => MvPolynomial.eval γ Q = 0) := by
        congr 1; funext γ; rw [hevalQ]
    _ ≤ (Q.totalDegree : ℝ≥0∞) / Fintype.card F := prCoin_mvEval_eq_zero_le _ hQ
    _ ≤ 1 / Fintype.card F := by gcongr; exact_mod_cast hdeg

end Verity.Game
