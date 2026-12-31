module

public import Proofs.Constructions.FlockTyped.MaskedSuffixError
import Proofs.Flock.Soundness.Accounting.PaddedNumbers
import security.Proofs.Transfer.Finite

/-! At level zero masking increases the rate and changes the number of queries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common FlockSoundness.Accounting
open _root_.Flock (F128)

private theorem schedule_check : ∀ m < 36, 25 ≤ m →
    let lv := hiddenLevel0 m
    let s := m1SqrtUp false m
    0 ≤ s ∧ (((2 ^ lv.cols + lv.tPad : ℕ) : ℚ) / 2 ^ lv.d ≤ s ^ 2) ∧
      padQueryUp (modelLevel lv) s * 2 ^ 103 * 2048 ≤ 2047 ∧
      Nat.log2 (lv.queries - 1) + 1 ≤ 9 := by
  decide +kernel

private theorem rate_le_pad (l : FlockSoundness.Accounting.Level) (t : ℕ) :
    l.rate ≤ l.padRate t := by
  unfold FlockSoundness.Accounting.Level.rate Level.padRate Level.logLen
  rw [inv_pow, pow_add, le_div_iff₀ (by positivity), mul_left_comm,
    inv_mul_cancel₀ (by positivity), mul_one]
  exact_mod_cast Nat.le_add_right (2 ^ l.logCols) t

theorem masked_radius_eq (S : Constraints) :
    let lv := hiddenLevel0 S.m
    maskedRadius S 0 = ⌊(2 : ℝ) ^ lv.d * (modelLevel lv).padRadius lv.tPad⌋₊ := by
  intro lv
  have plain : radAt S 0 = ⌊(2 : ℝ) ^ lv.d * (modelLevel lv).radius⌋₊ := by
    have := levelsAt_ge S.m
    unfold radAt lv
    rw [hiddenLevel0, hiddenSchedule_zero, levelOf, schedule_getD _ _ (by omega)]
    rfl
  apply min_eq_right
  rw [plain]
  apply Nat.floor_mono
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  unfold Level.padRadius Level.radius
  gcongr
  exact rate_le_pad _ _

theorem masked_queries_share (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (L : ℕ) (limit : L ≤ 12800) :
    let q : ℕ := 2 ^ 128
    let lv := hiddenLevel0 S.m
    let Q := hiddenSlots S.m
    let K := hiddenAlpha S.m
    (((q * (2 ^ lv.d - (maskedRadius S 0 + 1))) ^ Q / (2 ^ lv.d) ^ Q * q ^ K +
      q ^ Q * (K * q ^ (K - 1))) * q + (1 + L) * q ^ (Q + K)) * 2 ^ 103 ≤ q ^ (Q + K + 1) := by
  dsimp only
  rw [masked_radius_eq, show hiddenSlots S.m = (hiddenLevel0 S.m).queries from slots_length _]
  let lv := hiddenLevel0 S.m
  let l := modelLevel lv
  let s := m1SqrtUp false S.m
  obtain ⟨pos, rate, check, alpha⟩ := schedule_check S.m (by omega) large
  have hs : l.padRate lv.tPad ≤ (s : ℝ) ^ 2 := by
    have h := (Rat.cast_le (K := ℝ)).mpr rate
    push_cast at h
    unfold Level.padRate
    push_cast
    exact h
  have hu : (padQueryUp l s : ℝ) * 2 ^ 103 * 2048 ≤ 2047 := by
    have h := (Rat.cast_le (K := ℝ)).mpr check
    push_cast at h
    exact h
  have hq := padQueryError_le l lv.tPad s pos hs
  exact query_share lv.d lv.queries _ _ L _ _
    (outside_radius _ _ (Real.sqrt_nonneg _)) hq hu limit alpha

theorem masked_handover_error (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35)
    (N : ℕ) :
    maskedHandoverCost S coinList (maskedRadius S) (listAt S) (lanesBound S) N * 2 ^ 97 ≤ N := by
  have h : 22 ≤ S.m := by omega
  apply add_share (t := 2 ^ 97) _ (masked_suffix_error S h small N)
  apply scaled_count
  unfold handoverBound handoverDraws
  rw [Transfer.pairs_length]
  refine (Nat.mul_le_mul_left _ (by decide : 2 ^ 97 * 2 ≤ 2 ^ 102)).trans ?_
  apply mixed_share
  · have cols := (hidden_columns S.m h small).1
    have next : levelOf S.m 1 = levelAt S.m 1 :=
      schedule_getD _ _ (by have := levelsAt_ge S.m; omega)
    rw [← next] at cols
    rw [cols, sampleDraws_length, coinList_length]
    exact samples_share S small 0 (fun _ => listAt S 1) (listAt_le S _) (listAt_le S _)
  · rw [length_draws, coinList_length]
    exact masked_queries_share S large small _ (listAt_le S _)

end Constructions.FlockTyped.Deployed
