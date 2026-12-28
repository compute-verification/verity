import Definitions.Poub.Guarantees.RemoteSketch

/-!
# PoUB-P2's sketch term at three parameter sets, against the tree's `δSketch`

At `P = 24` passes, `N ≤ 2^32` units, `Q = 2^80` compressions: 16 rows (rank 12, `εrank = 2^-95`, `sketchRank_p2`), 64 rows
(rank 27, `εrank ≤ 2^-218` taken, not proved at 257 sectors), and one candidate seed a pass (`SketchBoundRun`'s expression
at `∑ G = 24`, receipt-hash queries still `Q`).
-/

set_option exponentiation.threshold 1100

namespace Verity.Constructions.Poub.Problems

open ResourceAccounting.Guarantees.Remote

/-- 16 rows, `Q = 2^80`: `3·2^-16 < δSketch ≤ 3·2^-16 + 2^-60`, that is `2^-14.415`. -/
theorem sixteen_rows {N : ℕ} (hN : N ≤ 2 ^ 32) :
    (3 : ℝ) / 2 ^ 16 < δSketch 96 257 (2 ^ 80) 24 N (1 / 2 ^ 95) ∧
      δSketch 96 257 (2 ^ 80) 24 N (1 / 2 ^ 95) ≤ 3 / 2 ^ 16 + 1 / 2 ^ 60 := by
  have h : (N : ℝ) ≤ 2 ^ 32 := by exact_mod_cast hN
  have h0 : (0 : ℝ) ≤ N := N.cast_nonneg
  unfold δSketch
  push_cast
  ring_nf
  norm_num
  constructor <;> linarith

/-- 64 rows, `Q = 2^80`, at a rank tail of at most `2^-218`: `2^-136 < δSketch ≤ 2^-136 + 2^-137`, under `2^-135.4`. -/
theorem sixtyfour_rows {N : ℕ} (hN : N ≤ 2 ^ 32) {ε : ℝ} (h0 : 0 ≤ ε) (hε : ε ≤ 1 / 2 ^ 218) :
    (1 : ℝ) / 2 ^ 136 < δSketch 216 513 (2 ^ 80) 24 N ε ∧
      δSketch 216 513 (2 ^ 80) 24 N ε ≤ 1 / 2 ^ 136 + 1 / 2 ^ 137 := by
  have h : (N : ℝ) ≤ 2 ^ 32 := by exact_mod_cast hN
  have hn : (0 : ℝ) ≤ N := N.cast_nonneg
  unfold δSketch
  push_cast
  ring_nf
  norm_num
  constructor <;> linarith

/-- One candidate seed a pass, 16 rows: `SketchBoundRun`'s `(∑ G)(ε + N/2^512) + (∑ qtot)/2^96 + (∑ G)²/2^257` at
`∑ G = 24`, `∑ qtot = 2^80`. The guess term stays: `2^-16 < δ ≤ 2^-16 + 2^-89`. -/
theorem live_seeds {N : ℕ} (hN : N ≤ 2 ^ 32) :
    (1 : ℝ) / 2 ^ 16 < 24 * (1 / 2 ^ 95 + N / 2 ^ 512) + 2 ^ 80 / 2 ^ 96 + 24 ^ 2 / 2 ^ 257 ∧
      24 * (1 / 2 ^ 95 + N / 2 ^ 512) + 2 ^ 80 / 2 ^ 96 + (24 : ℝ) ^ 2 / 2 ^ 257 ≤ 1 / 2 ^ 16 + 1 / 2 ^ 89 := by
  have h : (N : ℝ) ≤ 2 ^ 32 := by exact_mod_cast hN
  have hn : (0 : ℝ) ≤ N := N.cast_nonneg
  ring_nf
  norm_num
  constructor <;> linarith

end Verity.Constructions.Poub.Problems
