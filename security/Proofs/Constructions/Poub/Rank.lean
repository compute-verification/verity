import Definitions.Poub.Assumptions.RateAuditDeployed
import Mathlib.LinearAlgebra.Matrix.Rank
import Proofs.Poub.RateAudit.Windows
import Proofs.Poub.Bandwidth.Chip

/-!
# The sketch's rank tail, proved at `2^-84`

`sketchRank_p2`: `SketchRank 16 257 12` at `2^-84`. A subspace of dimension `d` holds at most `2^d` rows of signs
(`signs_in_subspace`), so 16 rows of rank at most 11 are 11 rows and five more in their span: at most
`C(16, 11)·2^-105` of all, in each of 257 sectors. The deployed tree's `2^-95.2491` counts over `F2` and is evaluated outside
Lean.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open ResourceAccounting.Tag Finset Module

/-- A row of signs, over `ℚ`. -/
def signRow {n : ℕ} (b : Fin n → Bool) : Fin n → ℚ := fun l => (sgn (b l) : ℚ)

theorem signRow_apply_inj {n : ℕ} {b b' : Fin n → Bool} {l : Fin n} (h : signRow b l = signRow b' l) : b l = b' l := by
  unfold signRow at h
  have h : sgn (b l) = sgn (b' l) := by exact_mod_cast h
  revert h; cases b l <;> cases b' l <;> decide

/-- **A subspace of dimension `d` holds at most `2^d` rows of signs**: `d` coordinates determine its vectors. -/
theorem signs_in_subspace {n : ℕ} (V : Submodule ℚ (Fin n → ℚ)) [DecidablePred fun b : Fin n → Bool => signRow b ∈ V] :
    #{b : Fin n → Bool | signRow b ∈ V} ≤ 2 ^ finrank ℚ V := by
  classical
  let φ : Fin n → Dual ℚ V := fun j => (LinearMap.proj j : (Fin n → ℚ) →ₗ[ℚ] ℚ).domRestrict V
  obtain ⟨κ, c, hc, hspan, hli⟩ := exists_linearIndependent' ℚ φ
  let : Fintype κ := Fintype.ofInjective c hc
  have hκ : Fintype.card κ ≤ finrank ℚ V := by
    rw [← Subspace.dual_finrank_eq (K := ℚ) (V := V)]; exact hli.fintype_card_le_finrank
  refine le_trans ?_ (Nat.pow_le_pow_right (by norm_num) hκ)
  rw [show 2 ^ Fintype.card κ = #(univ : Finset (κ → Bool)) by simp]
  refine card_le_card_of_injOn (fun b k => b (c k)) (fun _ _ => mem_univ _) fun b hb b' hb' h => ?_
  simp only [coe_filter, mem_univ, true_and, Set.mem_ofPred_eq] at hb hb'
  let x : V := ⟨signRow b, hb⟩ - ⟨signRow b', hb'⟩
  have h0 : ∀ f ∈ Submodule.span ℚ (Set.range φ), f x = 0 := by
    rw [← hspan]
    intro f hf
    induction hf using Submodule.span_induction with
    | mem f hf =>
      obtain ⟨k, rfl⟩ := hf
      have := congrFun h k
      simp only at this
      simp [φ, x, signRow, this]
    | zero => rfl
    | add f g _ _ hf hg => simp [hf, hg]
    | smul a f _ hf => simp [hf]
  funext l
  have := h0 (φ l) (Submodule.subset_span ⟨l, rfl⟩)
  exact signRow_apply_inj (sub_eq_zero.1 (by simpa [φ, x] using this))

/-- **At most `C(k, r)·2^(nr)·2^(r(k−r))` sign matrices have rank at most `r`**: `r` rows span the others. -/
theorem low_rank_card {k n r : ℕ} (hr : r ≤ k)
    [DecidablePred fun M : Signs k n => ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r] :
    #{M : Signs k n | ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r} ≤
      k.choose r * ((2 ^ r) ^ (k - r) * (2 ^ n) ^ r) := by
  classical
  let W (s : Finset (Fin k)) (g : s → Fin n → Bool) : Submodule ℚ (Fin n → ℚ) :=
    Submodule.span ℚ (Set.range fun i => signRow (g i))
  let B (s : Finset (Fin k)) : Finset (Signs k n) := {M | ∀ i, signRow (M i) ∈ W s fun j => M j}
  have hcover : ({M : Signs k n | ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r} : Finset _) ⊆
      (powersetCard r univ).biUnion B := by
    intro M hM
    have hM : ((signMatrix M).map (Int.cast : ℤ → ℚ)).rank ≤ r := (mem_filter.1 hM).2
    obtain ⟨κ, c, hc, hspan, hli⟩ := exists_linearIndependent' ℚ fun i => signRow (M i)
    let : Fintype κ := Fintype.ofInjective c hc
    have hκ : Fintype.card κ ≤ r := by
      refine le_trans (le_of_eq ?_) hM
      rw [Matrix.rank_eq_finrank_span_row, ← finrank_span_eq_card hli, hspan]
      rfl
    obtain ⟨s, hs, hcard⟩ := exists_superset_card_eq (s := univ.map ⟨c, hc⟩) (n := r) (by simpa using hκ) (by simpa using hr)
    refine mem_biUnion.2 ⟨s, mem_powersetCard.2 ⟨subset_univ _, hcard⟩, mem_filter.2 ⟨mem_univ _, fun i => ?_⟩⟩
    have hi : signRow (M i) ∈ Submodule.span ℚ (Set.range ((fun i => signRow (M i)) ∘ c)) := by
      rw [hspan]; exact Submodule.subset_span ⟨i, rfl⟩
    refine Submodule.span_mono ?_ hi
    rintro _ ⟨j, rfl⟩
    exact ⟨⟨c j, hs (mem_map.2 ⟨j, mem_univ _, rfl⟩)⟩, rfl⟩
  have hB : ∀ s ∈ powersetCard r (univ : Finset (Fin k)), #(B s) ≤ (2 ^ r) ^ (k - r) * (2 ^ n) ^ r := by
    intro s hs
    have hs : #s = r := (mem_powersetCard.1 hs).2
    refine (card_le_mul_card_image_of_maps_to (t := (univ : Finset (s → Fin n → Bool))) (f := fun M i => M i)
      (fun _ _ => mem_univ _) ((2 ^ r) ^ (k - r)) fun g _ => ?_).trans_eq (by simp [hs])
    have hW : finrank ℚ (W s g) ≤ r := (finrank_range_le_card _).trans_eq (by simp [hs])
    have : #(Fintype.piFinset fun _ : {i // i ∉ s} => ({b : Fin n → Bool | signRow b ∈ W s g} : Finset _)) ≤
        (2 ^ r) ^ (k - r) := by
      rw [Fintype.card_piFinset, prod_const, card_univ, Fintype.card_subtype_compl]
      simp only [Fintype.card_fin, Fintype.card_coe, hs]
      exact Nat.pow_le_pow_left ((signs_in_subspace _).trans (Nat.pow_le_pow_right (by norm_num) hW)) _
    refine le_trans (card_le_card_of_injOn (fun M i => M i.1) (fun M hM => ?_) fun M hM M' hM' h => ?_) this
    · obtain ⟨h1, rfl⟩ := mem_filter.1 hM
      exact Fintype.mem_piFinset.2 fun i => mem_filter.2 ⟨mem_univ _, (mem_filter.1 h1).2 i⟩
    · have e := (mem_filter.1 hM).2.trans (mem_filter.1 hM').2.symm
      funext i
      by_cases hi : i ∈ s
      · exact congrFun e ⟨i, hi⟩
      · exact congrFun h ⟨i, hi⟩
  refine (card_le_card hcover).trans (card_biUnion_le.trans ((sum_le_card_nsmul _ _ _ hB).trans_eq ?_))
  simp

open ResourceAccounting.RateSketch in
/-- The rank tail over `m` sectors is at most `m` times one block's count. -/
theorem sketchRank_of_card {k m r : ℕ} (hr : r ≤ k) : ResourceAccounting.Assumptions.SketchRank k m (r + 1)
    (m * ((k.choose r * ((2 ^ r) ^ (k - r) * (2 ^ 32) ^ r) : ℕ) / ((2 ^ 32) ^ k : ℕ))) := by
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
  exact low_rank_card hr

/-- **`SketchRank` at P2's parameters, proved at `2^-84`**: `257·C(16, 11)·2^-105`. -/
theorem sketchRank_p2 : ResourceAccounting.Assumptions.SketchRank 16 257 12 (ENNReal.ofReal (1 / 2 ^ 84)) := by
  refine (sketchRank_of_card (k := 16) (m := 257) (r := 11) (by norm_num)).trans ?_
  rw [show Nat.choose 16 11 = 4368 by decide]
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_div_of_pos (by positivity),
    ← ENNReal.ofReal_mul (by positivity)]
  exact ENNReal.ofReal_le_ofReal (by norm_num)

end Verity.Constructions.Poub
