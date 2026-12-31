module

public import Proofs.Constructions.FlockTyped.MaskedCosts
public import Proofs.Constructions.FlockTyped.Counts.Shares
public import Proofs.Constructions.FlockTyped.DeployedErrors
import Proofs.Flock.Soundness.Accounting.PaddedNumbers
import security.Proofs.Transfer.Finite

/-! The first batch, front checks and link use the same padded list. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common FlockSoundness.Accounting
open _root_.Flock (F128)

private theorem first_check : ∀ m < 36, 25 ≤ m →
    let lv := hiddenLevel0 m
    let l := modelLevel lv
    1 ≤ lv.tPad ∧ lv.d = lv.cols + 1 ∧ 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d ∧
      l.padListBound lv.tPad ≤ 200 ∧ lv.lanes ≤ 6 ∧ padMcaUp l ≤ 2 ^ 90 := by
  decide +kernel

private theorem start_ratio (n L a q x : ℕ) (field : q = 2 ^ 128) (wide : x = q * q)
    (limit : L ≤ 200) (coeff : a ≤ 2 ^ 100) :
    (L * (x ^ n * (x * x)) + q * (a * x ^ (n + 1))) * 2 ^ 119 ≤ q * (x ^ n * (x * x)) := by
  apply add_share
  · rw [Nat.mul_right_comm]
    exact Nat.mul_le_mul_right _ ((Nat.mul_le_mul_right _ limit).trans (by rw [field]; decide))
  · rw [Nat.mul_assoc q, Nat.mul_right_comm a, pow_succ x n, Nat.mul_comm _ (x ^ n * x)]
    apply Nat.mul_le_mul_left
    have ha : a * (2 ^ 119 * 2) ≤ x :=
      (Nat.mul_le_mul_right _ coeff).trans (by rw [wide, field]; decide)
    rw [← Nat.mul_assoc (x ^ n)]
    exact Nat.mul_le_mul_left _ ha

private theorem start_share (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (xs : List F128) (field : xs.length = 2 ^ 128) :
    startCost xs (hiddenLevel0 S.m) * 2 ^ 119 ≤ (startDraws xs S).length := by
  let lv := hiddenLevel0 S.m
  let l := modelLevel lv
  obtain ⟨pad, dims, room, limit, lanes, up⟩ := first_check S.m (by omega) large
  have bound := (padMcaA_bounds l lv.tPad pad dims room (hidden_dims S.m large small).2.2.2.2.1).2
  have loss : ⌊l.padMcaA lv.tPad⌋₊ ≤ 2 ^ 90 :=
    Nat.floor_le_of_le (bound.trans (by exact_mod_cast up))
  simp only [startCost, startDraws, Transfer.pairs_length, length_draws]
  apply start_ratio _ _ _ _ _ field (length_wides _) limit
  calc
    _ ≤ (2 ^ 6 + 1) * 2 ^ 90 + 200 * (2 * 6 + 1) :=
      Nat.add_le_add (Nat.mul_le_mul (Nat.add_le_add_right (Nat.pow_le_pow_right (by decide) lanes) _) loss)
        (Nat.mul_le_mul limit (Nat.add_le_add_right (Nat.mul_le_mul_left _ lanes) _))
    _ ≤ _ := by decide

private theorem front_list {L b n : ℕ} (limit : L ≤ 200) (front : b * 2 ^ 113 ≤ n) :
    L * b * 2 ^ 105 ≤ n := by
  rw [Nat.mul_comm L, Nat.mul_assoc]
  exact (Nat.mul_le_mul_left _ ((Nat.mul_le_mul_right _ limit).trans
    (by decide : 200 * 2 ^ 105 ≤ 2 ^ 113))).trans front

theorem masked_early_error (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (regions : S.regions.length ≤ 2 ^ 10) (N : ℕ) :
    maskedEarlyCost S coinList N * 2 ^ 103 ≤ N := by
  have limit := (first_check S.m (by omega) large).2.2.2.1
  have blocks : S.blocksLog ≤ 29 := by
    have := S.six
    have hm : S.m = S.blocksLog + S.kLog := rfl
    omega
  apply add_share (t := 2 ^ 103)
  · apply scaled_count
    exact (Nat.mul_le_mul_left _ (by decide : 2 ^ 103 * 2 ≤ 2 ^ 119)).trans
      (start_share S large small coinList coinList_length)
  rw [← pow_succ]
  apply add_share (t := 2 ^ 104)
  · apply scaled_count
    rw [length_frontCoinDraws, coinList_length]
    exact front_list limit (front_share S (by omega) small regions)
  · apply scaled_count
    rw [length_draws, length_draws, coinList_length]
    exact (Nat.mul_le_mul (Nat.mul_le_mul_right _ limit)
      (by decide : 2 ^ 104 * 2 ≤ 2 ^ 205)).trans (link_le _ blocks)

end Constructions.FlockTyped.Deployed
