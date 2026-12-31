module

public import Proofs.Constructions.FlockTyped.DeployedOpeningSound
public import Proofs.Constructions.FlockTyped.MaskedExtract
public import Proofs.Constructions.FlockTyped.MaskedSuffixCount
import Proofs.Flock.Soundness.Discharge.ZkHidden.Sched

/-! The padded code has a different rate at the first level. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Common

/-- Use the padded radius at level zero, capped at the ordinary radius
so that the existing list and fold theorems apply without weakening. -/
noncomputable def maskedRadius (S : Constraints) (j : ℕ) :=
  let lv := hiddenLevel0 S.m
  if j = 0 then min (radAt S 0) ⌊(2 : ℝ) ^ lv.d * (modelLevel lv).padRadius lv.tPad⌋₊
  else radAt S j

theorem maskedRadius_le (S : Constraints) (j : ℕ) : maskedRadius S j ≤ radAt S j := by
  cases j
  · exact min_le_left _ _
  · exact le_rfl

theorem hidden_dims (m : ℕ) (large : 25 ≤ m) (small : m ≤ 35) :
    let lv := hiddenLevel0 m
    lv.d ≤ 40 ∧ lv.cols + 1 ≤ lv.d ∧ lv.tPad ≤ 2 ^ lv.cols ∧ 1 < 2 ^ lv.cols + lv.tPad ∧
      0 < (modelLevel lv).padRadius lv.tPad ∧ lv.lanes = lanesAt m 0 ∧ 0 < lv.lanes ∧
      m - 7 = lv.lanes + lv.cols := by
  have all : ∀ m < 36, 25 ≤ m →
      let lv := hiddenLevel0 m
      lv.d ≤ 40 ∧ lv.cols + 1 ≤ lv.d ∧ lv.tPad ≤ 2 ^ lv.cols ∧ 1 < 2 ^ lv.cols + lv.tPad ∧
        100 * (2 ^ lv.cols + lv.tPad) ≤ 98 * 2 ^ lv.d ∧ lv.lanes = lanesAt m 0 ∧
        0 < lv.lanes ∧ m - 7 = lv.lanes + lv.cols := by decide
  obtain ⟨hd, cols, hy, hk, rate, rest⟩ := all m (by omega) large
  exact ⟨hd, cols, hy, hk, FlockSoundness.Discharge.ZkHidden.padRadius_pos rate, rest⟩

theorem within_maskedRadius (S : Constraints) (large : 25 ≤ S.m) (small : S.m ≤ 35) :
    let lv := hiddenLevel0 S.m
    (maskedRadius S 0 : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).padRadius lv.tPad := by
  intro lv
  have pos := (hidden_dims S.m large small).2.2.2.2.1
  exact (Nat.cast_le.mpr (min_le_right _ _)).trans
    (Nat.floor_le (mul_nonneg (pow_nonneg (by norm_num) _) pos.le))

theorem masked_lists (S : Constraints) (large : 22 ≤ S.m) (small : S.m ≤ 35) :
    ListSize packing omega S (maskedRadius S) (listAt S) := by
  intro j hj word gs pair near
  exact listSize S large small j hj word gs pair fun g hg => (near g hg).trans (maskedRadius_le S j)

theorem masked_folds (S : Constraints) (large : 22 ≤ S.m) (small : S.m ≤ 35) :
    LanesFold packing omega S (maskedRadius S)
      (fun l => seqs (FlockTyped.wides coinList) (levelOf S.m l).lanes) (lanesBound S) :=
  lanesFold_deployed S large small _ (maskedRadius_le S)

end Constructions.FlockTyped.Deployed
