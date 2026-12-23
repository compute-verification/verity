import Definitions.Poub.Assumptions.RateAuditDeployed
import Mathlib.Algebra.Field.ZMod
import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Card
import Mathlib.RingTheory.Localization.Module
import Mathlib.Combinatorics.Enumerative.DoubleCounting
import Proofs.Poub.RateAudit.Windows
import Proofs.Poub.Bandwidth.Chip

/-!
# The sketch's rank tail, proved at `2^-95`

`sketchRank_p2`: `SketchRank 16 257 12` at `2^-95`, the figure `timing.sign_rank_at_most` evaluates (`2^-95.2491`), by its own
route. Sign changes make a 16 × 32 sign matrix's first row and column `+1`; its rank over `ℚ` is then over the rank over `F2`
of the other 15 × 31 bits (`rank_bits_lt`), which are uniform. Those of rank at most 10 have a left kernel with at least
9,999,360 independent 5-tuples, and each tuple is in the left kernel of `2^310` matrices (`low_rank_two`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open ResourceAccounting.Tag Finset Module

/-- **Integer rows independent modulo 2 are independent over `ℚ`**: a relation's coefficients are divisible by every `2^n`. -/
theorem independent_of_mod_two {ι : Type} [Fintype ι] {n : ℕ} {v : ι → Fin n → ℤ}
    (h : LinearIndependent (ZMod 2) fun i l => ((v i l : ℤ) : ZMod 2)) :
    LinearIndependent ℚ fun i l => ((v i l : ℤ) : ℚ) := by
  have hdiv : ∀ m : ℕ, ∀ c : ι → ℤ, (∀ l, ∑ i, c i * v i l = 0) → ∀ i, (2 : ℤ) ^ m ∣ c i := by
    intro m
    induction m with
    | zero => intro c _ i; simp
    | succ m ih =>
      intro c hc
      have h2 : ∀ i, (2 : ℤ) ∣ c i := fun i => by
        have := Fintype.linearIndependent_iff.1 h (fun i => ((c i : ℤ) : ZMod 2)) (funext fun l => by
          have := congrArg (Int.cast : ℤ → ZMod 2) (hc l)
          push_cast at this
          simpa using this) i
        exact_mod_cast (ZMod.intCast_zmod_eq_zero_iff_dvd (c i) 2).1 this
      choose d hd using h2
      intro i
      have : ∀ l, ∑ i, d i * v i l = 0 := fun l => by
        have h := hc l
        simp only [hd, mul_assoc, ← mul_sum] at h
        simpa using h
      rw [hd i, pow_succ, mul_comm]
      exact mul_dvd_mul_left 2 (ih d this i)
  have hZ : LinearIndependent ℤ fun i l => ((v i l : ℤ) : ℚ) := by
    refine Fintype.linearIndependent_iff.2 fun c hc i => ?_
    have hc' : ∀ l, ∑ i, c i * v i l = 0 := fun l => by
      have := congrFun hc l
      simp only [Finset.sum_apply, zsmul_eq_mul, Pi.mul_apply, Pi.intCast_apply, Pi.zero_apply] at this
      exact_mod_cast this
    by_contra h0
    have := Int.le_of_dvd (abs_pos.2 h0) ((dvd_abs _ _).2 (hdiv (c i).natAbs c hc' i))
    have h3 : (c i).natAbs < 2 ^ (c i).natAbs := Nat.lt_two_pow_self
    rw [Int.abs_eq_natAbs] at this
    exact absurd (by exact_mod_cast this) (not_le.2 h3)
  exact (LinearIndependent.iff_fractionRing ℤ ℚ).1 hZ

/-- The matrices over `F2` of rank at most `r = k - d`: `d` independent vectors of the left kernel, counted. -/
theorem low_rank_two {k n d r : ℕ} (hr : r + d = k) [DecidablePred fun U : Matrix (Fin k) (Fin n) (ZMod 2) => U.rank ≤ r] :
    #{U : Matrix (Fin k) (Fin n) (ZMod 2) | U.rank ≤ r} * ∏ i : Fin d, (2 ^ d - 2 ^ (i : ℕ)) ≤
      (2 ^ k) ^ d * (2 ^ r) ^ n := by
  have hd : d ≤ k := by omega
  obtain rfl : r = k - d := by omega
  clear hr
  classical
  let T := {t : Fin d → Fin k → ZMod 2 // LinearIndependent (ZMod 2) t}
  let R (U : Matrix (Fin k) (Fin n) (ZMod 2)) (t : T) : Prop := ∀ j, Matrix.vecMul (t.1 j) U = 0
  have h1 : ∀ U ∈ ({U | U.rank ≤ k - d} : Finset (Matrix (Fin k) (Fin n) (ZMod 2))),
      ∏ i : Fin d, (2 ^ d - 2 ^ (i : ℕ)) ≤ #(bipartiteAbove R univ U) := by
    intro U hU
    let W := LinearMap.ker U.vecMulLinear
    have hW : d ≤ finrank (ZMod 2) W := by
      have h := U.vecMulLinear.finrank_range_add_finrank_ker
      have hr : finrank (ZMod 2) (LinearMap.range U.vecMulLinear) = U.rank := by
        rw [Matrix.rank_eq_finrank_span_row, range_vecMulLinear]
      have := (mem_filter.1 hU).2
      rw [hr, finrank_fin_fun] at h
      show d ≤ finrank (ZMod 2) (LinearMap.ker _)
      omega
    have hc := card_linearIndependent (K := ZMod 2) (V := W) hW
    calc ∏ i : Fin d, (2 ^ d - 2 ^ (i : ℕ))
        ≤ Nat.card {s : Fin d → W // LinearIndependent (ZMod 2) s} := by
          rw [hc]; simp only [ZMod.card]
          exact prod_le_prod fun i _ => Nat.sub_le_sub_right (Nat.pow_le_pow_right (by norm_num) hW) _
      _ ≤ _ := by
          rw [Nat.card_eq_fintype_card, ← card_univ]
          refine card_le_card_of_injOn (fun s => ⟨fun j => (s.1 j : Fin k → ZMod 2), s.2.map' W.subtype (by simp)⟩)
            (fun s _ => ?_) fun s _ s' _ h => ?_
          · exact mem_filter.2 ⟨mem_univ _, fun j => (s.1 j).2⟩
          · exact Subtype.ext (funext fun j => Subtype.ext (congrFun (congrArg Subtype.val h) j))
  have h2 : ∀ t ∈ (univ : Finset T), #(bipartiteBelow R {U | U.rank ≤ k - d} t) ≤ (2 ^ (k - d)) ^ n := by
    intro t _
    let f : (Fin k → ZMod 2) →ₗ[ZMod 2] (Fin d → ZMod 2) := Matrix.mulVecLin (Matrix.of t.1)
    have hf : Fintype.card (LinearMap.ker f) = 2 ^ (k - d) := by
      have h := f.finrank_range_add_finrank_ker
      have hr : finrank (ZMod 2) (LinearMap.range f) = d := by
        have : (Matrix.of t.1).rank = d := by
          have := LinearIndependent.rank_matrix (M := Matrix.of t.1) t.2
          simpa using this
        exact this
      rw [hr, finrank_fin_fun] at h
      rw [card_eq_pow_finrank (K := ZMod 2), ZMod.card]
      congr 1; omega
    rw [← hf, show Fintype.card (LinearMap.ker f) ^ n = #(univ : Finset (Fin n → LinearMap.ker f)) by simp]
    have hm : ∀ U ∈ bipartiteBelow R {U | U.rank ≤ k - d} t, ∀ l, U.col l ∈ LinearMap.ker f := fun U hU l => by
      have := (mem_filter.1 hU).2
      refine LinearMap.mem_ker.2 (funext fun j => ?_)
      exact congrFun (this j) l
    refine card_le_card_of_injOn (fun U l => if h : U.col l ∈ LinearMap.ker f then ⟨U.col l, h⟩ else 0)
      (fun _ _ => mem_univ _) fun U hU U' hU' h => ?_
    ext i l
    have := congrFun h l
    simp only [hm U hU l, hm U' hU' l, ↓reduceDIte] at this
    exact congrFun (congrArg Subtype.val this) i
  refine (card_mul_le_card_mul R h1 h2).trans (Nat.mul_le_mul_right _ ?_)
  refine (Fintype.card_subtype_le _).trans_eq ?_
  simp [← pow_mul]

/-- A sign matrix with its first row and column made `+1` by sign changes, as the bits of the rest. -/
def normal {k n : ℕ} (M : Signs (k + 1) (n + 1)) (i : Fin k) (l : Fin n) : Bool :=
  ((M i.succ l.succ ^^ M 0 l.succ) ^^ M i.succ 0) ^^ M 0 0

/-- Those bits over a ring. -/
def bits (A : Type) [Zero A] [One A] {k n : ℕ} (M : Signs (k + 1) (n + 1)) : Matrix (Fin k) (Fin n) A :=
  fun i l => if normal M i l then 1 else 0

/-- **A sign matrix's rank over `ℚ` is over its normalized bits' rank over `F2`.** -/
theorem rank_bits_lt {k n : ℕ} (M : Signs (k + 1) (n + 1)) :
    (bits (ZMod 2) M).rank < ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank := by
  classical
  obtain ⟨κ, c, hc, hspan, hli⟩ := exists_linearIndependent' (ZMod 2) (bits (ZMod 2) M).row
  let : Fintype κ := Fintype.ofInjective c hc
  have hκ : (bits (ZMod 2) M).rank = Fintype.card κ := by
    rw [Matrix.rank_eq_finrank_span_row, ← hspan, finrank_span_eq_card hli]
  have hQ : LinearIndependent ℚ fun j l => ((bits ℤ M (c j) l : ℤ) : ℚ) := by
    refine independent_of_mod_two (v := fun j => bits ℤ M (c j)) ?_
    convert hli using 1
    funext j l
    simp only [bits, Function.comp_apply, Matrix.row_apply]
    split <;> simp
  let s : Bool → ℚ := fun b => ((sgn b : ℤ) : ℚ)
  have hs : ∀ b, s b * s b = 1 := fun b => by cases b <;> simp [s, sgn]
  have hx : ∀ w x y z : Bool, s y * (s z * (1 - 2 * (((if ((w ^^ x) ^^ y) ^^ z then 1 else 0 : ℤ)) : ℚ))) = s w * s x := by
    rintro (_ | _) (_ | _) (_ | _) (_ | _) <;> norm_num [s, sgn]
  have hrow : LinearIndependent ℚ fun o : Option κ => ((signMatrix M).map (Int.cast : ℤ → ℚ)).row (o.elim 0 fun j => (c j).succ) := by
    refine Fintype.linearIndependent_iff.2 fun b hb => ?_
    have hl : ∀ l, b none * s (M 0 l) + ∑ j, b (some j) * s (M (c j).succ l) = 0 := fun l => by
      have := congrFun hb l
      simpa [Fintype.sum_option, signMatrix, s] using this
    let b' : κ → ℚ := fun j => b (some j) * s (M (c j).succ 0) * s (M 0 0)
    have h0 : b none + ∑ j, b' j = 0 := by
      have := congrArg (· * s (M 0 0)) (hl 0)
      simp only [add_mul, zero_mul, mul_assoc, hs, mul_one, sum_mul] at this
      simpa [b', mul_assoc] using this
    have h1 : ∀ l : Fin n, b none + ∑ j, b' j * (1 - 2 * ((bits ℤ M (c j) l : ℤ) : ℚ)) = 0 := fun l => by
      have := congrArg (· * s (M 0 l.succ)) (hl l.succ)
      simp only [add_mul, zero_mul, mul_assoc, hs, mul_one, sum_mul] at this
      rw [← this]
      congr 1
      refine sum_congr rfl fun j _ => ?_
      simp only [b', bits, normal, mul_assoc]
      exact congrArg _ (hx _ _ _ _)
    have h2 : ∀ j, b' j = 0 := by
      refine Fintype.linearIndependent_iff.1 hQ b' (funext fun l => ?_)
      have := h1 l
      simp only [mul_sub, mul_one, sum_sub_distrib] at this
      have h3 : ∑ j, b' j * (2 * ((bits ℤ M (c j) l : ℤ) : ℚ)) = 2 * ∑ j, b' j * ((bits ℤ M (c j) l : ℤ) : ℚ) := by
        rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply]
      linarith
    have hsne : ∀ x, s x ≠ 0 := fun x h => by have := hs x; rw [h] at this; norm_num at this
    rintro (_ | j)
    · simpa [h2] using h0
    · have := h2 j
      simpa [b', hsne] using this
  rw [hκ, Matrix.rank_eq_finrank_span_row]
  calc Fintype.card κ < Fintype.card (Option κ) := by simp
    _ = _ := (finrank_span_eq_card hrow).symm
    _ ≤ _ := Submodule.finrank_mono (Submodule.span_mono (by rintro _ ⟨o, rfl⟩; exact ⟨_, rfl⟩))

/-- Sign matrices of rank at most `r + 1` are at most `2^(n + 1 + k)` for each of their normalized bits, of rank at most `r`. -/
theorem low_rank_card {k n r : ℕ} [DecidablePred fun M : Signs (k + 1) (n + 1) => ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r + 1]
    [DecidablePred fun U : Matrix (Fin k) (Fin n) (ZMod 2) => U.rank ≤ r] :
    #{M : Signs (k + 1) (n + 1) | ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r + 1} ≤
      2 ^ (n + 1 + k) * #{U : Matrix (Fin k) (Fin n) (ZMod 2) | U.rank ≤ r} := by
  classical
  rw [show 2 ^ (n + 1 + k) = #(univ : Finset ((Fin (n + 1) → Bool) × (Fin k → Bool))) by simp [pow_add], ← card_product]
  refine card_le_card_of_injOn (fun M => ((M 0, fun i => M i.succ 0), bits (ZMod 2) M)) (fun M hM => ?_) fun M _ M' _ h => ?_
  · have := rank_bits_lt M
    have h := (mem_filter.1 hM).2
    exact mem_product.2 ⟨mem_univ _, mem_filter.2 ⟨mem_univ _, by show (bits (ZMod 2) M).rank ≤ r; omega⟩⟩
  · simp only [Prod.mk.injEq] at h
    obtain ⟨⟨h0, hc⟩, hb⟩ := h
    funext i l
    refine Fin.cases (congrFun h0 l) (fun i => ?_) i
    refine Fin.cases (congrFun hc i) (fun l => ?_) l
    have hn : normal M i l = normal M' i l := by
      have := congrFun (congrFun hb i) l
      simp only [bits] at this
      revert this
      cases normal M i l <;> cases normal M' i l <;> simp
    have e1 : M i.succ 0 = M' i.succ 0 := congrFun hc i
    unfold normal at hn
    rw [h0, e1] at hn
    simpa using hn

open ResourceAccounting.RateSketch in
/-- The rank tail over `m` sectors is at most `m` times one block's, given by a count `c` of its sign matrices. -/
theorem sketchRank_of_card {k m r c : ℕ}
    (hcard : ∀ [DecidablePred fun M : Signs k 32 => ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r],
      #{M : Signs k 32 | ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r} ≤ c) :
    ResourceAccounting.Assumptions.SketchRank k m (r + 1) (m * (c / ((2 ^ 32) ^ k : ℕ))) := by
  classical
  unfold ResourceAccounting.Assumptions.SketchRank
  refine (Bandwidth.pr_exists_le _).trans ?_
  refine (Finset.sum_le_card_nsmul _ _ _ fun u _ => ?_).trans_eq (by rw [card_univ, Fintype.card_fin, nsmul_eq_mul])
  let e : SketchSigns k m ≃ Signs k 32 × ({v : Fin m // v ≠ u} → Signs k 32) :=
    (Equiv.piComm _).trans (Equiv.funSplitAt u _)
  rw [ResourceAccounting.Rate.pr_equiv e]
  refine ResourceAccounting.Rate.pr_le_of_fiber _ _ fun rest => ?_
  rw [Pous.pr_def]
  have h : ∀ M : Signs k 32, (e.symm (M, rest)).block u = M := fun M => by
    funext i l
    have : e (e.symm (M, rest)) = (M, rest) := e.apply_symm_apply _
    exact congrFun (congrFun (congrArg Prod.fst this) i) l
  simp only [h, Nat.lt_succ_iff]
  have hc : Fintype.card (Signs k 32) = (2 ^ 32) ^ k := by simp
  rw [hc]
  gcongr
  exact hcard

set_option exponentiation.threshold 600 in
/-- **`SketchRank` at P2's parameters, proved at `2^-95`.** -/
theorem sketchRank_p2 : ResourceAccounting.Assumptions.SketchRank 16 257 12 (ENNReal.ofReal (1 / 2 ^ 95)) := by
  classical
  have h := low_rank_two (k := 15) (n := 31) (d := 5) (r := 10) rfl
  rw [show ∏ i : Fin 5, (2 ^ 5 - 2 ^ (i : ℕ)) = 9999360 by simp [Fin.prod_univ_succ]] at h
  rw [show (2 ^ 15) ^ 5 * (2 ^ 10) ^ 31 = 2 ^ 385 by rw [← pow_mul, ← pow_mul, ← pow_add]] at h
  refine (sketchRank_of_card (k := 16) (m := 257) (r := 11) (c := 2 ^ 47 * (2 ^ 385 / 9999360)) ?_).trans ?_
  · intro _
    refine (low_rank_card (k := 15) (n := 31) (r := 10)).trans (Nat.mul_le_mul_left _ ?_)
    rw [Nat.le_div_iff_mul_le (by norm_num)]
    exact h
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_div_of_pos (by positivity),
    ← ENNReal.ofReal_mul (by positivity)]
  exact ENNReal.ofReal_le_ofReal (by norm_num)

end Verity.Constructions.Poub
