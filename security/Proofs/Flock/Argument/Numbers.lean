import Proofs.Flock.Argument.Table.Collisions
import Proofs.Flock.Argument.Table.Numbers

/-!
# The headlines' errors as numbers

`soundError` and `knowledgeError` of a table game under one bound `κ` on the collision probability of every
finder `soundError_le_found` names (`FindersBelow`): the oracle term, `κ`, and `√κ` times a coefficient that is
a function of the schedule alone (`soundError_le_kappa`, `knowledgeError_le_kappa`).
-/

set_option autoImplicit false

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D] [Inhabited Sl] {A : Arith F K}

/-- The rewinding coefficient of a schedule: `√(2^logLen·Q)` summed over its levels after the first. -/
noncomputable def rewindSum (sch : Schedule) : ℝ :=
  ∑ ℓ ∈ Finset.Icc 1 sch.levels.length, Real.sqrt (2 ^ (lvOf sch ℓ).logLen * (lvOf sch ℓ).queries)

/-- **`κ` bounds the collision probability of every finder `soundError_le_found` names** at the prover `σ`:
level 0's, the self-clash's, and every repetition and level's. The finders' hash budgets are not modelled. -/
structure PlainTable.FindersBelow (I : PlainTable A) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (σ : Strategy (I.game H E Lf)) (κ : ℝ) : Prop where
  level0 : found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  self : found H (selfFinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ κ
  levels : ∀ r ℓ,
    found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ) ≤ κ

variable (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (Lf : Merkle.Leaf (List F) Sl D H) (I : PlainTable A)
  (σ : Strategy (I.game H E Lf)) {κ : ℝ}

/-- The rewinding terms of every repetition and level are at most `√κ·2·rewindSum`. -/
theorem rewinding_le_kappa (h : I.FindersBelow H E Lf σ κ) :
    ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) ≤
      Real.sqrt κ * (2 * rewindSum I.sch) := by
  have step : ∀ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (I.l₀ :: I.l₁ :: I.rest).length,
        Real.sqrt (2 ^ (lvOf I.sch ℓ).logLen * (lvOf I.sch ℓ).queries *
          found H (advRFinderL A H E Lf I.S I.m I.k0 I.l₀ I.l₁ I.rest I.ext I.hk0 I.hm I.ptLocal I.mPts r ℓ σ)) ≤
      Real.sqrt κ * rewindSum I.sch := by
    intro r _
    unfold rewindSum
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun ℓ _ => ?_
    rw [mul_comm (Real.sqrt κ), ← Real.sqrt_mul (by positivity)]
    exact Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (h.levels r ℓ) (by positivity))
  refine (Finset.sum_le_sum step).trans (le_of_eq ?_)
  simp
  ring

/-- **The soundness error under `κ`**: at most the oracle term, plus `κ`, plus `√κ` times
`2·rewindSum + √(2^(logLen₀+1)·Q₀)`. -/
theorem soundError_le_kappa (h : I.FindersBelow H E Lf σ κ) :
    I.soundError H E Lf σ ≤
      tableError I.sch (I.S.shape I.mPts) + κ +
        Real.sqrt κ * (2 * rewindSum I.sch + Real.sqrt (2 ^ (I.l₀.logLen + 1) * I.l₀.queries)) := by
  have h0 : Real.sqrt (2 ^ I.l₀.logLen * (2 * I.l₀.queries) *
      found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)) ≤
      Real.sqrt κ * Real.sqrt (2 ^ (I.l₀.logLen + 1) * I.l₀.queries) := by
    rw [mul_comm (Real.sqrt κ), ← Real.sqrt_mul (by positivity)]
    refine Real.sqrt_le_sqrt ?_
    calc (2 : ℝ) ^ I.l₀.logLen * (2 * I.l₀.queries) *
          found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ)
        ≤ 2 ^ I.l₀.logLen * (2 * I.l₀.queries) * κ := mul_le_mul_of_nonneg_left h.level0 (by positivity)
      _ = 2 ^ (I.l₀.logLen + 1) * I.l₀.queries * κ := by ring
  have := soundError_le_found H E Lf I σ
  have := rewinding_le_kappa H E Lf I σ h
  have := h.self
  linarith

/-- **The knowledge error under `κ`** at `reruns` reruns: at most the oracle term, plus `κ`, plus
`√κ·2·rewindSum`, plus `reruns·κ + 2^logLen₀/(e·reruns)`. -/
theorem knowledgeError_le_kappa (h : I.FindersBelow H E Lf σ κ) (reruns : ℕ) :
    I.knowledgeError H E Lf σ reruns ≤
      tableError I.sch (I.S.shape I.mPts) + κ + Real.sqrt κ * (2 * rewindSum I.sch) +
        (reruns * κ + 2 ^ I.l₀.logLen / (Real.exp 1 * reruns)) := by
  have := knowledgeError_le_found H E Lf I σ reruns
  have := rewinding_le_kappa H E Lf I σ h
  have := h.self
  have : (reruns : ℝ) * found H (adv₀FinderL A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ) ≤ reruns * κ :=
    mul_le_mul_of_nonneg_left h.level0 (Nat.cast_nonneg _)
  linarith

/-! ## At `m = 25` -/

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] [Inhabited D] [Inhabited Sl] in
/-- **The rewinding coefficient at `m = 25`** is at most `738.98`: levels 1 to 3 have `2^11`, `2^9`, `2^7`
symbols and `106`, `71`, `53` queries. -/
theorem rewindSum_25 {sch : Schedule} (h : fast100 25 = some sch) : rewindSum sch ≤ 73898 / 100 := by
  obtain rfl : Accounting.mk 25 6 [12, 9, 6, 3] 3 = sch := Option.some.inj h
  have hlen : (Accounting.mk 25 6 [12, 9, 6, 3] 3).levels.length = 4 := by decide
  have l1 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 1).logLen = 11 := by decide
  have q1 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 1).queries = 106 := by decide
  have l2 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 2).logLen = 9 := by decide
  have q2 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 2).queries = 71 := by decide
  have l3 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 3).logLen = 7 := by decide
  have q3 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 3).queries = 53 := by decide
  have q4 : (lvOf (Accounting.mk 25 6 [12, 9, 6, 3] 3) 4).queries = 0 := by decide
  have hI : Finset.Icc 1 4 = ({1, 2, 3, 4} : Finset ℕ) := by decide
  unfold rewindSum
  rw [hlen, hI, Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_insert (by decide),
    Finset.sum_singleton, l1, q1, l2, q2, l3, q3, q4]
  have a1 : Real.sqrt (2 ^ 11 * ((106 : ℕ) : ℝ)) ≤ 46594 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have a2 : Real.sqrt (2 ^ 9 * ((71 : ℕ) : ℝ)) ≤ 19067 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have a3 : Real.sqrt (2 ^ 7 * ((53 : ℕ) : ℝ)) ≤ 8237 / 100 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  rw [Nat.cast_zero, mul_zero, Real.sqrt_zero]
  linarith

/-- **The soundness error at `m = 25`** for a statement shape in range, under `κ`: at most
`2^-205 + κ + 3368·√κ`. -/
theorem soundError_le_of_25 (h25 : I.S.m = 25) (hst : (I.S.shape I.mPts).InRange)
    (h : I.FindersBelow H E Lf σ κ) :
    I.soundError H E Lf σ ≤ (2 : ℝ) ^ (-(205 : ℝ)) + κ + 3368 * Real.sqrt κ := by
  have hs := I.hsch
  rw [h25] at hs
  have hr := rewindSum_25 hs
  obtain ⟨hL, hQ⟩ := level0_of_25 I h25
  have h0 : Real.sqrt (2 ^ (I.l₀.logLen + 1) * (I.l₀.queries : ℝ)) ≤ 18899 / 10 := by
    rw [hL, hQ]
    exact Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have ht := tableError_le I.S I.hsch I.mPts hst
  have := soundError_le_kappa H E Lf I σ h
  have := mul_le_mul_of_nonneg_left
    (show 2 * rewindSum I.sch + Real.sqrt (2 ^ (I.l₀.logLen + 1) * (I.l₀.queries : ℝ)) ≤ 3368 by linarith)
    (Real.sqrt_nonneg κ)
  linarith

/-- **The knowledge error at `m = 25` and `2^(13+b)` reruns** for a statement shape in range, under `κ`: at
most `2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b`. -/
theorem knowledgeError_le_25 (h25 : I.S.m = 25) (hst : (I.S.shape I.mPts).InRange)
    (h : I.FindersBelow H E Lf σ κ) (b : ℕ) :
    I.knowledgeError H E Lf σ (2 ^ (13 + b)) ≤
      (2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b) := by
  have hs := I.hsch
  rw [h25] at hs
  have hr := rewindSum_25 hs
  obtain ⟨hL, -⟩ := level0_of_25 I h25
  have ht := tableError_le I.S I.hsch I.mPts hst
  have hk := knowledgeError_le_kappa H E Lf I σ h (2 ^ (13 + b))
  rw [hL] at hk
  have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp (by norm_num)
  have hc : ((2 ^ (13 + b) : ℕ) : ℝ) = 2 ^ (13 + b) := by push_cast; rfl
  rw [hc] at hk
  have hlist : (2 : ℝ) ^ 13 / (Real.exp 1 * 2 ^ (13 + b)) ≤ (1 / 2) ^ b := by
    rw [div_le_iff₀ (by positivity), pow_add]
    calc (2 : ℝ) ^ 13 = (1 / 2) ^ b * (1 * (2 ^ 13 * 2 ^ b)) := by
          rw [one_div, inv_pow]; field_simp
      _ ≤ (1 / 2) ^ b * (Real.exp 1 * (2 ^ 13 * 2 ^ b)) := by gcongr
  have := mul_le_mul_of_nonneg_left (show 2 * rewindSum I.sch ≤ 1478 by linarith) (Real.sqrt_nonneg κ)
  exact hk.trans (add_le_add (add_le_add (add_le_add ht le_rfl) (by rw [mul_comm (1478 : ℝ)]; exact this))
    (add_le_add le_rfl hlist))

end FlockArgument
