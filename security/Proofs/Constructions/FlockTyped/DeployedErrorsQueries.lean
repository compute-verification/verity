import Proofs.Constructions.FlockTyped.DeployedErrors

/-! The queries' counts at the deployed parameters are small: at every level below the last, and at the last, the
count `queriesBound` at the deployed radius, times 2^103, is at most the query block's draws (`queries_small`,
`last_small`). The radius is bounded below by a rational one (`radLow`, from `sqrtUp`'s bound on √ρ), the count only
grows as the radius shrinks (`queriesBound_anti`), and the rational count is checked by exact arithmetic at each m
from 22 to 35 and each level. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Common

/-- **Level l's radius from below**: 2^d·(1 − `sqrtUp` ρ − 1/200), rounded down, as numbers. -/
def radLow (m l : Nat) : Nat :=
  2 ^ (levelOf m l).d * (200 * (10 ^ 8 * 2 ^ ((levelOf m l).rate / 2)) -
      200 * (if (levelOf m l).rate % 2 = 0 then 10 ^ 8 else 70710679) - 10 ^ 8 * 2 ^ ((levelOf m l).rate / 2)) /
    (200 * (10 ^ 8 * 2 ^ ((levelOf m l).rate / 2)))

/-- `sqrtUp` as the quotient `radLow` reads. -/
theorem sqrtUp_eq (r : Nat) : ((FlockSoundness.Accounting.sqrtUp r : ℚ) : ℝ) =
    ((if r % 2 = 0 then 10 ^ 8 else 70710679 : Nat) : ℝ) / (10 ^ 8 * 2 ^ (r / 2)) := by
  unfold FlockSoundness.Accounting.sqrtUp
  have h : ∀ k : Nat, ((1 / 2 : ℝ)) ^ k * 2 ^ k = 1 := fun k => by rw [← mul_pow]; norm_num
  split_ifs
  · push_cast; field_simp; linear_combination (10 ^ 8 : ℝ) * h (r / 2)
  · push_cast; field_simp; linear_combination h (r / 2)

/-- **The rational radius is below the deployed one** at every level, at 22 ≤ m ≤ 35. -/
theorem radLow_le (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (l : Nat) (hl : l ≤ lastIndex S.m) :
    radLow S.m l ≤ radAt S l := by
  have ok := (levels_good S.m h1 h2 l hl).1
  have sq := FlockSoundness.Accounting.sqrt_rate_le _ ok.2.1
  unfold radAt
  refine Nat.le_floor ?_
  unfold FlockSoundness.Accounting.Level.radius FlockSoundness.Accounting.eta
  simp only [modelLevel] at ok sq ⊢
  have r1 : 1 ≤ (levelOf S.m l).rate := ok.1
  have r7 : (levelOf S.m l).rate ≤ 7 := ok.2.1
  rw [sqrtUp_eq] at sq
  unfold radLow
  generalize (levelOf S.m l).rate = r at r1 r7 sq ⊢
  generalize (levelOf S.m l).d = d
  refine (Nat.cast_div_le).trans ?_
  have hd : (0 : ℝ) ≤ 2 ^ d := by positivity
  interval_cases r <;> norm_num at sq ⊢ <;>
    (rw [mul_div_assoc]; refine mul_le_mul_of_nonneg_left ?_ hd; linarith)

/-- **The queries' count only grows as the radius shrinks.** -/
theorem queriesBound_anti (S : Constraints) (rad rad' : Nat → Nat) (n L l : Nat) (le : rad l ≤ rad' l) :
    queriesBound S rad' n L l ≤ queriesBound S rad n L l := by
  unfold queriesBound
  gcongr

/-- The queries' count at `radLow` against the query block's draws, below the last level, at every m from 22 to 35. -/
theorem queries_table : ∀ m < 36, 22 ≤ m → ∀ l < lastIndex m,
    ((((2 ^ 128) * (2 ^ (levelOf m l).d - (radLow m l + 1))) ^ ((levelOf m l).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length / (2 ^ (levelOf m l).d) ^ ((levelOf m l).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length *
      (2 ^ 128) ^ (Nat.log2 ((levelOf m l).queries - 1) + 1) + (2 ^ 128) ^ ((levelOf m l).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length * ((Nat.log2 ((levelOf m l).queries - 1) + 1) * (2 ^ 128) ^ ((Nat.log2 ((levelOf m l).queries - 1) + 1) - 1))) * (2 ^ 128) +
      (1 + (modelLevel (levelOf m (l + 1))).listBound) * (2 ^ 128) ^ (((levelOf m l).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length + (Nat.log2 ((levelOf m l).queries - 1) + 1))) * 2 ^ 103 ≤ (2 ^ 128) ^ (((levelOf m l).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length + (Nat.log2 ((levelOf m l).queries - 1) + 1) + 1) := by
  decide +kernel

/-- The same at the last level, its list one table. -/
theorem last_table : ∀ m < 36, 22 ≤ m →
    ((((2 ^ 128) * (2 ^ (levelOf m (lastIndex m)).d - (radLow m (lastIndex m) + 1))) ^ ((levelOf m (lastIndex m)).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length / (2 ^ (levelOf m (lastIndex m)).d) ^ ((levelOf m (lastIndex m)).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length *
      (2 ^ 128) ^ (Nat.log2 ((levelOf m (lastIndex m)).queries - 1) + 1) + (2 ^ 128) ^ ((levelOf m (lastIndex m)).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length * ((Nat.log2 ((levelOf m (lastIndex m)).queries - 1) + 1) * (2 ^ 128) ^ ((Nat.log2 ((levelOf m (lastIndex m)).queries - 1) + 1) - 1))) * (2 ^ 128) +
      (1 + 1) * (2 ^ 128) ^ (((levelOf m (lastIndex m)).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length + (Nat.log2 ((levelOf m (lastIndex m)).queries - 1) + 1))) * 2 ^ 103 ≤ (2 ^ 128) ^ (((levelOf m (lastIndex m)).strata.flatMap (fun c => (List.range (2 ^ c)).map (fun s => (c, s)))).length + (Nat.log2 ((levelOf m (lastIndex m)).queries - 1) + 1) + 1) := by
  decide +kernel

/-- **queries**: below the last level, the queries' count at the deployed radius, times 2^103, is at most the query
    block's draws, at 22 ≤ m ≤ 35. -/
theorem queries_small (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    ∀ l < lastIndex S.m, queriesBound S (radAt S) (2 ^ 128) (listAt S (l + 1)) l * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S l + alphaCount S l + 1) := fun l hl =>
  (Nat.mul_le_mul_right _ (queriesBound_anti S (fun _ => radLow S.m l) (radAt S) _ _ l
    (radLow_le S h1 h2 l (by omega)))).trans (queries_table S.m (by omega) h1 l hl)

/-- **last**: at the last level, the queries' count at the deployed radius and one table, times 2^103, is at most
    the query block's draws, at 22 ≤ m ≤ 35. -/
theorem last_small (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    queriesBound S (radAt S) (2 ^ 128) 1 (lastIndex S.m) * 2 ^ 103 ≤
      (2 ^ 128) ^ (slotCount S (lastIndex S.m) + alphaCount S (lastIndex S.m) + 1) :=
  (Nat.mul_le_mul_right _ (queriesBound_anti S (fun _ => radLow S.m (lastIndex S.m)) (radAt S) _ _ _
    (radLow_le S h1 h2 _ le_rfl))).trans (last_table S.m (by omega) h1)

end Constructions.FlockTyped.Deployed
