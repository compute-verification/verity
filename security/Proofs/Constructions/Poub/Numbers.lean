import Definitions.Poub.Remote.Sample
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# PoUB, the pooled bound at concrete parameters

`Sample.pooled n U d δ` is the most wrong receipts the pooled bound leaves to a session: at most `ln(1/δ)/s` of them whatever
sizes the prover picks (`pooled_le_log`), and `n·U·min(1 − s/U, share (n·s) δ)` at equal sizes (`pooled_even`). The numbers
are at the deployed session.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Numbers

open ResourceAccounting.Remote.Sample

/-- The share of a session's sampled weight the pooled budget allows wrong: `1 − δ^(1/S)` at `S` samples in all. -/
noncomputable def share (S : ℕ) (δ : ℝ) : ℝ := 1 - δ ^ ((S : ℝ)⁻¹)

/-- The most of a session's receipts an accepted run can have wrong outside `δ`, any sizes, `s` samples a window. -/
noncomputable def anyShare (s : ℕ) (δ : ℝ) : ℝ := -Real.log δ / s

/-- The deployed δ, `2^-40`. -/
noncomputable def DELTA : ℝ := 1 / 2 ^ 40

theorem budget_eq (S : ℕ) (δ : ℝ) : budget S δ = S * share S δ := rfl

theorem share_nonneg {S : ℕ} {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) : 0 ≤ share S δ := by
  unfold share
  have := Real.rpow_le_one h0 h1 (inv_nonneg.2 (Nat.cast_nonneg S))
  linarith

/-- The budget is at most `ln(1/δ)`, at every number of samples. -/
theorem budget_le_log (S : ℕ) {δ : ℝ} (h0 : 0 < δ) (h1 : δ ≤ 1) : budget S δ ≤ -Real.log δ := by
  rcases Nat.eq_zero_or_pos S with rfl | hS
  · have := Real.log_nonpos h0.le h1
    simp only [budget, Nat.cast_zero, zero_mul]
    linarith
  · have hS' : (0 : ℝ) < S := Nat.cast_pos.2 hS
    have e := Real.add_one_le_exp (Real.log δ * (S : ℝ)⁻¹)
    rw [budget, Real.rpow_def_of_pos h0]
    have : (S : ℝ) * (Real.log δ * (S : ℝ)⁻¹) = Real.log δ := by field_simp
    nlinarith

/-! ## The pooled bound as a function of the parameters -/

/-- **Any sizes**: the pooled bound of windows each drawing `min(s, U_t)` is at most `ln(1/δ)/s` of their receipts. -/
theorem pooled_le_log (n s : ℕ) (U : Fin n → ℕ) (hs : 0 < s) {δ : ℝ} (h0 : 0 < δ) (h1 : δ ≤ 1) :
    pooled n U (fun t => min s (U t)) δ ≤ anyShare s δ * ∑ t, (U t : ℝ) := by
  have hs' : (0 : ℝ) < s := Nat.cast_pos.2 hs
  set B := budget (∑ t, min s (U t)) δ with hB
  have hB0 : 0 ≤ B := by rw [hB, budget_eq]; exact mul_nonneg (Nat.cast_nonneg _) (share_nonneg h0.le h1)
  have hBl : B ≤ -Real.log δ := budget_le_log _ h0 h1
  have hl : 0 ≤ -Real.log δ := hB0.trans hBl
  refine Real.sSup_le ?_ (mul_nonneg (div_nonneg hl hs'.le) (Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _))
  rintro x ⟨f, ⟨hf, hsum⟩, rfl⟩
  have term : ∀ t, f t * U t ≤ (B / s) * U t := by
    intro t
    obtain ⟨f0, f1⟩ := hf t
    rcases le_total s (U t) with h | h
    · have hd : ((min s (U t) : ℕ) : ℝ) = s := by rw [min_eq_left h]
      have one : (min s (U t) : ℝ) * f t ≤ ∑ j, (min s (U j) : ℕ) * f j := by
        have := Finset.single_le_sum (f := fun j => ((min s (U j) : ℕ) : ℝ) * f j)
          (fun j _ => mul_nonneg (Nat.cast_nonneg _) (hf j).1) (Finset.mem_univ t)
        simpa using this
      have : f t ≤ B / s := by
        rw [le_div_iff₀ hs']
        have := one.trans hsum
        simp only [Nat.cast_min] at hd this ⊢
        rw [hd] at this
        linarith
      exact mul_le_mul_of_nonneg_right this (Nat.cast_nonneg _)
    · rcases Nat.eq_zero_or_pos (U t) with hz | hz
      · simp [hz]
      · have hU : (0 : ℝ) < U t := Nat.cast_pos.2 hz
        have : f t ≤ 0 := by
          have := f1
          beta_reduce at this
          rw [min_eq_right h, div_self hU.ne'] at this
          linarith
        nlinarith [div_nonneg hB0 hs'.le]
  calc ∑ t, f t * U t ≤ ∑ t, (B / s) * U t := Finset.sum_le_sum fun t _ => term t
    _ = (B / s) * ∑ t, (U t : ℝ) := by rw [Finset.mul_sum]
    _ ≤ anyShare s δ * ∑ t, (U t : ℝ) := by
      refine mul_le_mul_of_nonneg_right ?_ (Finset.sum_nonneg fun _ _ => Nat.cast_nonneg _)
      exact div_le_div_of_nonneg_right hBl hs'.le

/-- **Equal sizes**: `n` windows of `U` receipts each drawing `s ≤ U` have pooled bound exactly
`n·U·min(1 − s/U, share (n·s) δ)`. -/
theorem pooled_even (n s U : ℕ) (hn : 0 < n) (hs : 0 < s) (hsU : s ≤ U) {δ : ℝ} (h0 : 0 ≤ δ) (h1 : δ ≤ 1) :
    pooled n (fun _ => U) (fun _ => s) δ = n * U * min (1 - (s : ℝ) / U) (share (n * s) δ) := by
  have hs' : (0 : ℝ) < s := Nat.cast_pos.2 hs
  have hU : (0 : ℝ) < U := lt_of_lt_of_le hs' (Nat.cast_le.2 hsU)
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  have hsum : ∑ _t : Fin n, s = n * s := by simp
  have hcap : 0 ≤ 1 - (s : ℝ) / U := by
    rw [sub_nonneg, div_le_one hU]; exact Nat.cast_le.2 hsU
  have hsh := share_nonneg (S := n * s) h0 h1
  set m := min (1 - (s : ℝ) / U) (share (n * s) δ) with hm
  have upper : ∀ f : Fin n → ℝ, ((∀ t, 0 ≤ f t ∧ f t ≤ 1 - (s : ℝ) / U) ∧
      ∑ t, (s : ℝ) * f t ≤ budget (∑ _t : Fin n, s) δ) → ∑ t, f t * U ≤ n * U * m := by
    rintro f ⟨hf, hb⟩
    rw [hsum, budget_eq] at hb
    rw [hm, mul_min_of_nonneg _ _ (by positivity)]
    refine le_min ?_ ?_
    · calc ∑ t, f t * U ≤ ∑ _t : Fin n, (1 - (s : ℝ) / U) * U :=
            Finset.sum_le_sum fun t _ => mul_le_mul_of_nonneg_right (hf t).2 hU.le
        _ = n * U * (1 - (s : ℝ) / U) := by simp; ring
    · have e : ∑ t, f t * U = (U / s) * ∑ t, (s : ℝ) * f t := by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun t _ => ?_; field_simp
      rw [e]
      calc (U / s : ℝ) * ∑ t, (s : ℝ) * f t ≤ (U / s) * (((n * s : ℕ) : ℝ) * share (n * s) δ) :=
            mul_le_mul_of_nonneg_left hb (by positivity)
        _ = n * U * share (n * s) δ := by push_cast; field_simp
  refine le_antisymm (Real.sSup_le ?_ (by positivity)) ?_
  · rintro x ⟨f, hf, rfl⟩
    exact upper f hf
  · have mem : (fun _ : Fin n => m) ∈ {f : Fin n → ℝ | (∀ t, 0 ≤ f t ∧ f t ≤ 1 - (s : ℝ) / U) ∧
        ∑ t, (s : ℝ) * f t ≤ budget (∑ _t : Fin n, s) δ} := by
      refine ⟨fun _ => ⟨le_min hcap hsh, min_le_left _ _⟩, ?_⟩
      rw [hsum, budget_eq]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      push_cast
      have : m ≤ share (n * s) δ := min_le_right _ _
      have : (0 : ℝ) ≤ n * s := by positivity
      nlinarith
    refine le_of_eq_of_le ?_ (le_csSup ⟨n * U * m, ?_⟩ ⟨_, mem, rfl⟩)
    · simp; ring
    · rintro x ⟨f, hf, rfl⟩
      exact upper f hf

/-! ## At the deployed session: six windows, 1,024 samples a window, `δ = 2^-40` -/

theorem delta_pos : 0 < DELTA := by unfold DELTA; positivity

theorem delta_le_one : DELTA ≤ 1 := by unfold DELTA; norm_num

/-- `share S 2^-40` against a fraction, in the natural numbers. -/
theorem share_le_iff {a D S : ℕ} (hS : 0 < S) (hD : 0 < D) (ha : a ≤ D) :
    share S DELTA ≤ (a : ℝ) / D ↔ (D - a) ^ S * 2 ^ 40 ≤ D ^ S := by
  have hD' : (0 : ℝ) < D := Nat.cast_pos.2 hD
  have e : 1 - (a : ℝ) / D = ((D - a : ℕ) : ℝ) / D := by rw [Nat.cast_sub ha]; field_simp
  rw [share, sub_le_comm, e, Real.le_rpow_inv_iff_of_pos (by positivity) delta_pos.le (Nat.cast_pos.2 hS), Real.rpow_natCast,
    div_pow, DELTA, div_le_div_iff₀ (by positivity) (by positivity), one_mul]
  exact_mod_cast Iff.rfl

/-- **Equal windows, deployed**: the share of the session's receipts the pooled bound allows wrong is between
0.4502510% and 0.4502511%. -/
theorem share_deployed : (4502510 / 1000000000 : ℝ) < share 6144 DELTA ∧ share 6144 DELTA ≤ 4502511 / 1000000000 := by
  have low := (share_le_iff (a := 4502510) (D := 1000000000) (S := 6144) (by norm_num) (by norm_num) (by norm_num)).not.2
    (by decide +kernel)
  have high := (share_le_iff (a := 4502511) (D := 1000000000) (S := 6144) (by norm_num) (by norm_num) (by norm_num)).2
    (by decide +kernel)
  exact ⟨by simpa using low, by simpa using high⟩

theorem anyShare_eq (s : ℕ) : anyShare s DELTA = 40 * Real.log 2 / s := by
  simp only [anyShare, DELTA, one_div, Real.log_inv, Real.log_pow]; push_cast; ring

/-- **Any sizes, deployed**: `ln(2^40)/1,024`, between 2.70760% and 2.70761%; under 2.71%. -/
theorem anyShare_deployed : (270760 / 10000000 : ℝ) < anyShare 1024 DELTA ∧ anyShare 1024 DELTA ≤ 270761 / 10000000 ∧
    anyShare 1024 DELTA ≤ 271 / 10000 := by
  rw [anyShare_eq]
  have l := Real.log_two_gt_d9
  have u := Real.log_two_lt_d9
  push_cast
  refine ⟨by linarith, by linarith, by linarith⟩

/-- **Equal windows, deployed**: six windows of one size `U ≥ 1,024` have a pooled bound of at most 0.4502511% of their
receipts. -/
theorem pooled_even_deployed {U : ℕ} (hU : 1024 ≤ U) :
    pooled 6 (fun _ => U) (fun _ => 1024) DELTA ≤ 4502511 / 1000000000 * (6 * U) := by
  rw [pooled_even 6 1024 U (by norm_num) (by norm_num) hU delta_pos.le delta_le_one]
  have : min (1 - ((1024 : ℕ) : ℝ) / U) (share (6 * 1024) DELTA) ≤ 4502511 / 1000000000 :=
    (min_le_right _ _).trans share_deployed.2
  push_cast at this ⊢
  nlinarith [show (0 : ℝ) ≤ U from Nat.cast_nonneg U]

end Verity.Constructions.Poub.Numbers
