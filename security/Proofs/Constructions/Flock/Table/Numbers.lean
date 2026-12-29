import Proofs.Constructions.Flock.Table.Game
import Proofs.Flock.Soundness.Accounting.Numbers

/-!
# The oracle term at the deployed schedule

`tableError_le`: the part of every table error that no prover affects is at most `2^-205` at `fast100`. The knowledge
error needs more than `2^logLen₀/e` reruns to say anything; `knowledgeError_le_pow` is its value at `2^(logLen₀ + b)`.
-/

namespace FlockArgument

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.Discharge.Exec Verity Verity.Game

/-- The oracle term is at most `2^-205` at the deployed schedule, for a statement shape in range. -/
theorem tableError_le (S : Statement) {sch : Schedule} (hsch : fast100 S.m = some sch) (mPts : ℕ)
    (hst : (S.shape mPts).InRange) : tableError sch (S.shape mPts) ≤ (2 : ℝ) ^ (-(205 : ℝ)) := by
  have hm : 22 ≤ S.m ∧ S.m ≤ 35 := by
    by_contra hc
    have : fast100 S.m = none := by
      unfold fast100
      split <;> simp_all
    simp_all
  rcases Nat.lt_or_ge S.m 34 with h | h
  · exact tableError_le_of_le_33 hm.1 (by omega) hsch _ hst
  · exact tableError_le_of_34_35 h hm.2 hsch _ hst

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D Sl : Type} [Inhabited D]

/-- The knowledge error at `2^(logLen₀ + b)` reruns: `b` bits of extraction error, with `adv₀` multiplied by the
reruns. -/
theorem knowledgeError_le_pow {A : Arith F K} (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A) (σ : Strategy (I.game H E Lf)) (b : ℕ) :
    I.knowledgeError H E Lf σ (2 ^ (I.l₀.logLen + b)) ≤
      I.epsMinus H E Lf σ +
        (2 ^ (I.l₀.logLen + b) * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ + (1 / 2) ^ b) := by
  have he : (1 : ℝ) ≤ Real.exp 1 := Real.one_le_exp (by norm_num)
  have h : (2 : ℝ) ^ I.l₀.logLen / (Real.exp 1 * (2 : ℝ) ^ (I.l₀.logLen + b)) ≤ (1 / 2) ^ b := by
    rw [div_le_iff₀ (by positivity), pow_add]
    calc (2 : ℝ) ^ I.l₀.logLen = (1 / 2) ^ b * (1 * (2 ^ I.l₀.logLen * 2 ^ b)) := by
          rw [one_div, inv_pow]; field_simp
      _ ≤ (1 / 2) ^ b * (Real.exp 1 * (2 ^ I.l₀.logLen * 2 ^ b)) := by gcongr
  unfold FlockTable.knowledgeError
  push_cast
  linarith

omit [Fintype F] [DecidableEq F] [Fintype K] [DecidableEq K] in
/-- At `m = 25` the level-0 codeword has `2^13` symbols and the verifier opens `218` positions. -/
theorem level0_of_25 {A : Arith F K} (I : FlockTable A) (h : I.S.m = 25) :
    I.l₀.logLen = 13 ∧ I.l₀.queries = 218 := by
  have h0 : (fast100 I.S.m).map (fun s => ((lvOf s 0).logLen, (lvOf s 0).queries)) = some (13, 218) := by
    rw [h]; decide
  rw [I.hsch] at h0
  simpa [lvOf] using h0

/-- The knowledge error at `m = 25` and `2^(13 + b)` reruns. -/
theorem knowledgeError_le_of_25 {A : Arith F K} (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (Lf : Merkle.Leaf (List F) Sl D H) (I : FlockTable A) (h : I.S.m = 25) (σ : Strategy (I.game H E Lf)) (b : ℕ) :
    I.knowledgeError H E Lf σ (2 ^ (13 + b)) ≤
      I.epsMinus H E Lf σ + (2 ^ (13 + b) * adv₀L A H E Lf I.S I.sch I.hm I.ptLocal I.mPts σ + (1 / 2) ^ b) := by
  have := knowledgeError_le_pow H E Lf I σ b
  rwa [(level0_of_25 I h).1] at this

end FlockArgument
