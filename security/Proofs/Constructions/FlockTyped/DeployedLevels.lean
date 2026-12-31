module

public import Proofs.Constructions.FlockTyped.OpeningLanesFold
public import Proofs.Constructions.FlockTyped.DrawsBack

/-! The deployed levels: every level of a schedule at 22 ≤ m ≤ 35 good as the model's (`levels_good`), and the deployed
radius (`radAt`, within the model's: `within_radAt`) and lists (`listAt`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity

theorem levelsAt_le (m : Nat) : levelsAt m ≤ 7 := by unfold levelsAt; split_ifs <;> omega

/-- **Every level of a schedule at 22 ≤ m ≤ 35 is good as the model's**: its rate, columns and length in range. -/
theorem levels_good (m : Nat) (h1 : 22 ≤ m) (h2 : m ≤ 35) :
    ∀ l ≤ lastIndex m, (modelLevel (levelOf m l)).Ok ∧ (modelLevel (levelOf m l)).Fits := by
  have all : ∀ m < 36, 22 ≤ m → ∀ l < 8, l ≤ lastIndex m →
      (modelLevel (levelOf m l)).Ok ∧ (modelLevel (levelOf m l)).Fits := by decide
  intro l hl
  have : lastIndex m ≤ 6 := by
    have := levelsAt_le m
    rw [lastIndex, length_schedule]; omega
  exact all m (by omega) h1 l (by omega) hl

/-- **The deployed radius** at level l: the positions of the level's 2^d within the model's proximity radius
    `1 − √ρ − η` (`Level.radius`, η = 1/200), rounded down. -/
noncomputable def radAt (S : Constraints) (l : Nat) : Nat :=
  ⌊(2 : ℝ) ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius⌋₊

/-- **The deployed list** at level l: the model's list bound `100·2^r` (`Accounting.Level.listBound`). -/
def listAt (S : Constraints) (l : Nat) : Nat := (modelLevel (levelOf S.m l)).listBound

theorem radius_nonneg (lv : FlockSoundness.Accounting.Level) (h : 1 ≤ lv.logInvRate) : 0 ≤ lv.radius := by
  unfold FlockSoundness.Accounting.Level.radius FlockSoundness.Accounting.Level.rate FlockSoundness.Accounting.eta
  have hr : (2⁻¹ : ℝ) ^ lv.logInvRate ≤ (199 / 200) ^ 2 :=
    (pow_le_of_le_one (by norm_num) (by norm_num) (by omega)).trans (by norm_num)
  have := Real.sqrt_le_sqrt hr
  rw [Real.sqrt_sq (by norm_num)] at this
  linarith

/-- **The deployed radius is within the model's** at every level, at 22 ≤ m ≤ 35. -/
theorem within_radAt (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) : ∀ l ≤ lastIndex S.m,
    (radAt S l : ℝ) ≤ 2 ^ (levelOf S.m l).d * (modelLevel (levelOf S.m l)).radius := fun l hl =>
  Nat.floor_le (mul_nonneg (pow_nonneg (by norm_num) _) (radius_nonneg _ (levels_good S.m h1 h2 l hl).1.1))

end Constructions.FlockTyped.Deployed
