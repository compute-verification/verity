module

public import Mathlib.Data.Nat.Basic

/-! Combining error bounds expressed as fractions of finite draw counts. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- Rounding down when changing the total number of trials preserves the bound. -/
theorem scaled_count (count : ℕ) {bad total scale : ℕ} (h : bad * scale ≤ total) :
    count * bad / total * scale ≤ count := by
  by_cases empty : total = 0
  · simp [empty]
  apply Nat.le_of_mul_le_mul_right _ (Nat.pos_of_ne_zero empty)
  rw [Nat.mul_right_comm]
  refine Nat.le_trans (Nat.mul_le_mul_right _ (Nat.div_mul_le_self _ _)) ?_
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ h

theorem add_share {a b t N : ℕ} (ha : a * (t * 2) ≤ N) (hb : b * (t * 2) ≤ N) :
    (a + b) * t ≤ N := by
  rw [← Nat.mul_assoc] at ha hb
  rw [Nat.add_mul]
  omega

end Constructions.FlockTyped
