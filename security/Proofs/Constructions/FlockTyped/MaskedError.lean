module

public import Proofs.Constructions.FlockTyped.MaskedQueryError
public import Proofs.Constructions.FlockTyped.MaskedEarlyError
public import Proofs.Constructions.FlockTyped.PadError
public import Proofs.Constructions.FlockTyped.MaskedCount

/-! Algebraic error of either masked repetition, before charging for
missing openings and collisions. No independence between repetitions. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed

theorem masked_algebra_error (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (regions : S.regions.length ≤ 2 ^ 10) (N : ℕ) :
    (sessionPadCost S N + maskedAlgebraCost S N) * 2 ^ 96 ≤ N := by
  unfold maskedAlgebraCost
  rw [Nat.add_left_comm]
  refine add_share (t := 2 ^ 96) (masked_handover_error S large small N) ?_
  refine add_share ?_ ?_
  · exact (Nat.mul_le_mul_left _ (by decide : 2 ^ 96 * 2 * 2 ≤ 2 ^ 114)).trans
      (sessionPadCost_le S small N)
  · exact (Nat.mul_le_mul_left _ (by decide : 2 ^ 96 * 2 * 2 ≤ 2 ^ 103)).trans
      (masked_early_error S large small regions N)

end Constructions.FlockTyped.Deployed
