import Proofs.Constructions.FlockTyped.Algebra.Sums
import Mathlib.Algebra.CharP.Two
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! The lincheck's law, at a field of characteristic 2: the check reads the computation's own response at the
computation's own claim. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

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
