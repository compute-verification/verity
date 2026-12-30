import constructions.FlockTyped.Lincheck
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.CharP.Two
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! The lincheck's law, at a field of characteristic 2: the check reads the computation's own response at the
computation's own claim. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

omit [CharP F 2] in
theorem foldr_add (f : ℕ → F) (a : F) (l : List ℕ) : l.foldr (fun i s => f i + s) a = (l.map f).sum + a := by
  induction l with
  | nil => simp
  | cons i l ih => simp [ih, add_assoc]

omit [CharP F 2] in
theorem sum_eq (h : ℕ) (f : ℕ → F) : sum h f = ∑ i ∈ range h, f i := by
  induction h with
  | zero => rfl
  | succ h ih =>
    rw [Finset.sum_range_succ, ← ih]
    simp only [sum, List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil, add_zero, foldr_add]

omit [CharP F 2] in
theorem dot_eq (v w : ℕ → F) : dot (fun s : Fin 64 => w s.val) v = sum 64 fun s => v s * w s := by
  have finRange : ∀ (m : ℕ) (g : Fin m → F), (List.finRange m).foldr (fun s acc => g s + acc) 0 = ∑ i, g i := by
    intro m
    induction m with
    | zero => intro g; simp
    | succ m ih =>
      intro g
      rw [List.finRange_succ, List.foldr_cons, List.foldr_map, Fin.sum_univ_succ]
      exact congrArg _ (ih fun i => g i.succ)
  rw [sum_eq, ← Fin.sum_univ_eq_sum_range]
  rw [← finRange 64 fun s => v s * w s]
  simp only [dot, mul_comm]

/-- One round moves the claim about 2h entries to the claim about the halves. -/
theorem update_round (h : ℕ) (r : F) (c z : ℕ → F) :
    update (sum (2 * h) fun i => c i * z i) (message h c z) r =
      sum h fun i => halve h r c i * halve h r z i := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  simp only [update, message, halve, sum_eq, two_mul, Finset.sum_range_add]
  simp only [Nat.add_comm h, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  linear_combination (c (i + h) * z (i + h) * (1 + 2 * r)) * two

theorem rounds_claim : ∀ (n : ℕ) (r : Fin n → F) (c z : ℕ → F),
    Fin.foldl n (fun claim i => update claim (messages n r c z i) (r i)) (sum (64 * 2 ^ n) fun i => c i * z i) =
      sum 64 fun s => fold 64 n r c s * fold 64 n r z s
  | 0, _, _, _ => by simp [Fin.foldl_zero, fold]
  | n + 1, r, c, z => by
    rw [Fin.foldl_succ]
    have : 64 * 2 ^ (n + 1) = 2 * (64 * 2 ^ n) := by ring
    rw [this]
    change Fin.foldl n (fun claim i => update claim (messages n (fun i => r i.succ) _ _ i) (r i.succ))
      (update (sum (2 * (64 * 2 ^ n)) fun i => c i * z i) (message (64 * 2 ^ n) c z) (r 0)) = _
    rw [update_round]
    exact rounds_claim n _ _ _

/-- **Completeness.** At the claim Σ c·z the check returns, on the lincheck's response, the lincheck's claim, and its
equation holds: both sides are that claim, Σ c'·z' of the folded tables, true of the folded witness whenever the
incoming claim was. -/
theorem lincheck_correct {n : ℕ} (r : Fin n → F) (c z : ℕ → F) :
    check r c (sum (64 * 2 ^ n) fun i => c i * z i) (lincheckTables r c z).2 =
      ((lincheckTables r c z).1.1, ((lincheckTables r c z).1.1, (lincheckTables r c z).1.1)) := by
  simp only [check, claimAfter, lincheckTables, rounds_claim, dot_eq]

end Constructions.FlockTyped
