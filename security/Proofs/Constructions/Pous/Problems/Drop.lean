import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Fin
import Mathlib.Tactic.NormNum

/-!
# PoUS scratch: the drop-blocks strategy at a point

A store that keeps every block of `C*` but `m` of its `N`, by lookup, answers `k` sequential uniform challenges exactly
when none names a dropped block. The headline bound `δ + ε` of any point must sit above that strategy's pass rate.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous.Problems

/-- `k` uniform indices into `N` blocks miss the `m` dropped ones (`Fin` values below `m`) in `(N − m)^k` of the
`N^k` draws. -/
theorem avoid_card (N k m : ℕ) :
    (Finset.univ.filter fun I : Fin k → Fin N => ∀ j, m ≤ (I j).val).card = (N - m) ^ k := by
  classical
  have h : (Finset.univ.filter fun I : Fin k → Fin N => ∀ j, m ≤ (I j).val) =
      Fintype.piFinset fun _ => Finset.univ.filter fun i : Fin N => m ≤ i.val := by
    ext I; simp [Fintype.mem_piFinset]
  rw [h, Fintype.card_piFinset, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  congr 1
  have : (Finset.univ.filter fun i : Fin N => m ≤ i.val) = (Finset.univ.filter fun i : Fin N => i.val < m)ᶜ := by
    ext i; simp
  rw [this, Finset.card_compl, Fintype.card_fin, Fin.card_filter_val_lt]
  omega

/-- The deployed point: `2^19` blocks of 16,448 bits, `S₀ = ⌊18/19 · 2^19 · 16448⌋`. Dropping `27,595` blocks fits
`S₀`, dropping one fewer does not. -/
theorem deployed_drop_fits :
    (2 ^ 19 - 27595) * 16448 ≤ 2 ^ 19 * 16448 * 18 / 19 ∧
      ¬ (2 ^ 19 - 27594) * 16448 ≤ 2 ^ 19 * 16448 * 18 / 19 := by
  decide

/-- **The drop-blocks strategy at the deployed point passes 105 rounds with probability in `(3/1000, 1/100)`**: below
`δ = 1%`, so it refutes nothing, and the bound leaves a factor under 3 above the trivial attack. -/
theorem deployed_drop_pass :
    (3 / 1000 : ℚ) < ((2 ^ 19 - 27595 : ℚ) / 2 ^ 19) ^ 105 ∧ ((2 ^ 19 - 27595 : ℚ) / 2 ^ 19) ^ 105 < 1 / 100 := by
  constructor <;> norm_num

/-- **`k` the deployed bound needs against that strategy alone**: at `ρ = 18/19` it passes `k = 85` rounds above `1%`
and `k = 86` below. -/
theorem drop_rounds_needed :
    (1 / 100 : ℚ) < ((2 ^ 19 - 27595 : ℚ) / 2 ^ 19) ^ 85 ∧ ((2 ^ 19 - 27595 : ℚ) / 2 ^ 19) ^ 86 < 1 / 100 := by
  constructor <;> norm_num

/-- **The list's point (9 blocks, `k = 8`)**: the same strategy keeps 8 of 9 blocks, and the list's `k` would have to
reach 40 for it to pass below `1%`. -/
theorem list_rounds_needed :
    (1 / 100 : ℚ) < (8 / 9 : ℚ) ^ 39 ∧ (8 / 9 : ℚ) ^ 40 < 1 / 100 := by
  constructor <;> norm_num

end Verity.Constructions.Pous.Problems
