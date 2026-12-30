module

public import Proofs.Core.Game.StatClose
public import security.Definitions.Protocols.Sampled

/-! Statistical closeness in a fixed unit `δ` as a `Verity.Security.Sampled.Closeness` of `PMF`: grade `e` is total
variation at most `e·δ`. -/

@[expose] public section

set_option autoImplicit false

namespace Verity

open scoped ENNReal

/-- **Statistical closeness in the unit `δ`**: `close e P Q` is `StatClose (e·δ) P Q`. -/
noncomputable def statCloseness (δ : ℝ≥0∞) : Security.Sampled.Closeness PMF where
  close e P Q := StatClose (e * δ) P Q
  refl P := by simpa using StatClose.refl P
  mono h hc := hc.mono (by gcongr)
  trans h₁ h₂ := by
    rw [Nat.cast_add, add_mul]
    exact h₁.trans h₂
  bind hp hf := by
    rw [Nat.cast_add, add_mul]
    exact (hp.bind _).trans (StatClose.bind_right _ hf)

/-- **The hashed-leaves bound in numbers**: at `2^-193` per leaf and at most `2^64` leaves, `2·n·2^-193 ≤ 2^-128`. -/
theorem two_mul_leaves_le {n : ℕ} (h : n ≤ 2 ^ 64) :
    2 * (n : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
  calc 2 * (n : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ)
      ≤ 2 * ((2 ^ 64 : ℕ) : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by gcongr
    _ = (2 : ℝ≥0∞) ^ (65 : ℤ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by
        congr 1
        norm_cast
    _ = (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
        rw [← ENNReal.zpow_add (by norm_num) (by norm_num)]
        norm_num

end Verity
