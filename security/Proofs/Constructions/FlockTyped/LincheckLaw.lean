import Proofs.Constructions.FlockTyped.Algebra.Sums
import Proofs.Constructions.FlockTyped.TableRoundsLaw
import Mathlib.Algebra.CharP.Two
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Ring

/-! The lincheck's law, at a field of characteristic 2: the check reads the computation's own response at the
computation's own claim. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-- The lincheck's claim about its tables with n rounds left, Σ c·z. -/
def lincheckClaim (n : ℕ) (_ : Fin n → Unit) (c z : ℕ → F) : F := sum (64 * 2 ^ n) fun i => c i * z i

/-- The lincheck's true claim after the coins l, with n rounds in all, on the tables c and z. -/
def lincheckTruth (n : ℕ) (l : List F) (c z : ℕ → F) : F := trueClaim lincheckHalve lincheckClaim n (fun _ => ()) l c z

theorem lincheckTruth_fold (n : ℕ) (r : Fin n → F) (c z : ℕ → F) :
    lincheckTruth n (before r n) c z = sum 64 fun s => fold 64 n r c s * fold 64 n r z s :=
  trueClaim_before lincheckHalve lincheckClaim n _ r c z

variable [CharP F 2]

/-- One round moves the claim about 2h entries to the claim about the halves. -/
theorem update_round (h : ℕ) (r : F) (c z : ℕ → F) :
    update (sum (2 * h) fun i => c i * z i) (message h c z) r =
      sum h fun i => halve h r c i * halve h r z i := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  simp only [update, message, halve, sum_eq, two_mul, Finset.sum_range_add]
  simp only [Nat.add_comm h, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  linear_combination (c (i + h) * z (i + h) * (1 + 2 * r)) * two

theorem lincheck_moves : Moves lincheckHalve lincheckMessage (fun _ => update) (lincheckClaim (F := F)) fun _ => True :=
  fun n x _ e c z => by
    rw [lincheckClaim, show 64 * 2 ^ (n + 1) = 2 * (64 * 2 ^ n) by ring]
    exact update_round _ e c z

/-- **The lincheck's rounds**: on the honest messages the claim Σ c·z ends at Σ c'·z' of the folded tables. -/
theorem rounds_claim (n : ℕ) (r : Fin n → F) (c z : ℕ → F) :
    claimAfter r (sum (64 * 2 ^ n) fun i => c i * z i) (messages n r c z) =
      sum 64 fun s => fold 64 n r c s * fold 64 n r z s :=
  lincheck_moves.rounds n _ r c z fun _ => trivial

/-- **Completeness.** At the claim Σ c·z the check returns, on the lincheck's response, the lincheck's claim, and its
equation holds: both sides are that claim, Σ c'·z' of the folded tables, true of the folded witness whenever the
incoming claim was. -/
theorem lincheck_correct {n : ℕ} (r : Fin n → F) (c z : ℕ → F) :
    check r c (sum (64 * 2 ^ n) fun i => c i * z i) (lincheckTables r c z).2 =
      ((lincheckTables r c z).1.1, ((lincheckTables r c z).1.1, (lincheckTables r c z).1.1)) := by
  simp only [check, lincheckTables_eq, rounds_claim, dot_eq]

end Constructions.FlockTyped
