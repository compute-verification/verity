module

public import Proofs.Constructions.FlockTyped.Counts.Shares
public import Proofs.Constructions.FlockTyped.DeployedErrors
public import Proofs.Constructions.FlockTyped.MaskedRadius
import security.Proofs.Transfer.Finite

/-! Only level zero changes its query schedule under masking. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common
open _root_.Flock (F128)

theorem sampleDraws_length {F : Type} (xs : List F) (c : ℕ) :
    (sampleDraws xs (c + 4)).length = xs.length ^ (2 * c + 10) := by
  rw [sampleDraws, length_flatMap_const _ _ _ fun _ => length_flatMap_const _ _ _ fun _ =>
    length_flatMap_const _ _ _ fun _ => List.length_map _]
  simp only [length_draws]
  ring

theorem mixed_share {a b x y : ℕ} (samples : a * 2 ^ 111 ≤ x) (queries : b * 2 ^ 103 ≤ y) :
    (a * y + x * b) * 2 ^ 102 ≤ x * y := by
  have left : a * y * 2 ^ 103 ≤ x * y := by
    rw [Nat.mul_right_comm]
    exact Nat.mul_le_mul_right _ ((Nat.mul_le_mul_left a (by decide : 2 ^ 103 ≤ 2 ^ 111)).trans samples)
  have right : x * b * 2 ^ 103 ≤ x * y := by
    rw [Nat.mul_assoc]
    exact Nat.mul_le_mul_left _ queries
  exact add_share left right

private theorem suffix_share (S : Constraints) (large : 22 ≤ S.m) (small : S.m ≤ 35)
    (xs : List F128) (field : xs.length = 2 ^ 128)
    (l : ℕ) (pos : 0 < l) (lt : l < lastIndex S.m) :
    suffixBound xs S (maskedRadius S) l (listAt S (l + 1)) * 2 ^ 102 ≤
      (suffixDraws xs S l).length := by
  unfold suffixBound suffixDraws
  rw [Transfer.pairs_length]
  apply mixed_share
  · rw [(next_columns S.m l large small lt).1, sampleDraws_length, field]
    exact samples_share S small l _ (listAt_le S _) (listAt_le S _)
  · rw [length_draws, field]
    have radius : maskedRadius S l = radAt S l := ite_eq_right pos.ne'
    unfold queriesBound
    rw [radius]
    exact queries_share_at S large small l lt.le _ (listAt_le S _)

private theorem tail_count (m N t : ℕ) (f : ℕ → ℕ)
    (each : ∀ l, 0 < l → l < m → f l * t ≤ N) :
    ((List.range m).tail.map f).sum * t ≤ (m - 1) * N := by
  cases m with
  | zero => simp
  | succ m =>
    rw [List.range_succ_eq_map, List.tail_cons, List.map_map, Nat.succ_sub_one]
    exact sum_range_le m N t _ (fun l lt => each (l + 1) (Nat.succ_pos _) (Nat.succ_lt_succ lt))

private theorem suffix_sum {a b c N : ℕ} (ha : a * 2 ^ 150 ≤ 6 * N)
    (hb : b * 2 ^ 102 ≤ 5 * N) (hc : c * 2 ^ 103 ≤ N) :
    (a + b + c) * 2 ^ 98 ≤ N := by
  have sum : (a + b + c) * 2 ^ 102 ≤ 6 * N + 5 * N + N := by
    rw [Nat.add_mul, Nat.add_mul]
    exact Nat.add_le_add (Nat.add_le_add
      ((Nat.mul_le_mul_left _ (by decide : 2 ^ 102 ≤ 2 ^ 150)).trans ha) hb)
      ((Nat.mul_le_mul_left _ (by decide : 2 ^ 102 ≤ 2 ^ 103)).trans hc)
  rw [show (2 : ℕ) ^ 102 = 2 ^ 98 * 16 by decide, ← Nat.mul_assoc] at sum
  exact Nat.le_of_mul_le_mul_right (sum.trans (by omega : 6 * N + 5 * N + N ≤ N * 16)) (by decide)

theorem masked_suffix_error (S : Constraints) (large : 22 ≤ S.m) (small : S.m ≤ 35) (N : ℕ) :
    maskedSuffixCost S coinList (maskedRadius S) (listAt S) (lanesBound S) N * 2 ^ 98 ≤ N := by
  let R := lastIndex S.m
  have upper : R ≤ 6 := lastIndex_le S.m
  have pos : 0 < R := by
    have h := levelsAt_ge S.m
    simp only [R, lastIndex, length_schedule]
    omega
  have lanes := tail_count (R + 1) N (2 ^ 150) (laneCost S coinList (listAt S) (lanesBound S) N)
    (fun l _ lt => by
      unfold laneCost
      apply scaled_count
      rw [length_seqs, length_wides, coinList_length]
      exact lanes_share S large small l (Nat.le_of_lt_succ lt))
  have samples := tail_count R N (2 ^ 102)
    (sampleQueryCost S coinList (maskedRadius S) (listAt S) N)
    (fun l p lt => scaled_count N (suffix_share S large small coinList coinList_length l p lt))
  have terminal : N * queriesBound S (maskedRadius S) coinList.length 1 R /
      coinList.length ^ (slotCount S R + alphaCount S R + 1) * 2 ^ 103 ≤ N := by
    apply scaled_count
    have radius : maskedRadius S R = radAt S R := ite_eq_right pos.ne'
    unfold queriesBound
    rw [radius, coinList_length]
    exact queries_share_at S large small R le_rfl 1 (by decide)
  have a := lanes.trans (Nat.mul_le_mul_right N (by omega : R + 1 - 1 ≤ 6))
  have b := samples.trans (Nat.mul_le_mul_right N (by omega : R - 1 ≤ 5))
  exact suffix_sum a b terminal

end Constructions.FlockTyped.Deployed
