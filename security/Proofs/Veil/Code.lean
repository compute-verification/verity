module

public import ArkLib.Data.CodingTheory.InterleavedCode
public import ArkLib.Data.CodingTheory.ProximityGap.BCIKS20.AffineLines.UniqueDecoding
public import ArkLib.Data.CodingTheory.ReedSolomon
public import Definitions.Core.Game
import Proofs.Core.Game.Basic

/-!
# The pads code

VEIL commits to its pads with a Reed–Solomon code over `F`: a message of `L` coefficients is encoded at `N` points
(`enc`). This module holds what the inner proof needs of that code, on ArkLib's `ReedSolomon.code`: encoding is injective
for `L ≤ N`, two codewords agreeing on `L` positions are equal, a word close to two codewords in the unique-decoding
regime decodes to one message (`agree_unique`), and BCIKS20's correlated agreement on lines as a coin bound
(`prCoin_close_le`).
-/

@[expose] public section

namespace Veil

open Verity Verity.Game
open scoped ENNReal NNReal

variable {F : Type} [Field F]

/-- The Reed–Solomon encoding of a message read as the coefficients of `Σ_i m_i X^i`, at the points `dom` (§3). -/
def enc {N L : ℕ} (dom : Fin N ↪ F) (m : Fin L → F) : Fin N → F :=
  fun j => ∑ i, m i * dom j ^ (i : ℕ)

/-- The first `s` coefficients of a pads message: the pads `h` (or `mu`), without the code's padding. -/
def head {s nP : ℕ} (m : Fin (s + nP) → F) : Fin s → F := fun i => m (Fin.castAdd nP i)

/-- `u` and `v` agree on at least `(1 − δ)·N` positions. -/
def Agree {N : ℕ} (δ : ℝ≥0) (u v : Fin N → F) : Prop :=
  ∃ S : Finset (Fin N), (1 - δ) * (N : ℝ≥0) ≤ S.card ∧ ∀ j ∈ S, u j = v j

section Code

open Polynomial

variable {N L : ℕ} (dom : Fin N ↪ F)

theorem enc_eq_evalOnPoints (m : Fin L → F) :
    enc dom m = ReedSolomon.evalOnPoints dom ((degreeLTEquiv F L).symm m : F[X]) := by
  funext j
  simp [enc, ReedSolomon.evalOnPoints, degreeLTEquiv, eval_monomial]

theorem enc_mem (m : Fin L → F) : enc dom m ∈ ReedSolomon.code dom L := by
  rw [enc_eq_evalOnPoints]
  exact Submodule.mem_map.2 ⟨_, ((degreeLTEquiv F L).symm m).2, rfl⟩

theorem exists_enc {v : Fin N → F} (hv : v ∈ ReedSolomon.code dom L) : ∃ m : Fin L → F, enc dom m = v := by
  obtain ⟨p, hp, rfl⟩ := Submodule.mem_map.1 hv
  refine ⟨degreeLTEquiv F L ⟨p, hp⟩, ?_⟩
  rw [enc_eq_evalOnPoints, LinearEquiv.symm_apply_apply]

theorem natDegree_lt_of_mem [DecidableEq F] {p : F[X]} (hp : p ∈ degreeLT F L) (hL : 0 < L) :
    p.natDegree < L := by
  by_cases h0 : p = 0
  · simp [h0, hL]
  · exact (natDegree_lt_iff_degree_lt h0).2 (mem_degreeLT.1 hp)

theorem enc_injective [DecidableEq F] (hL : L ≤ N) {m m' : Fin L → F} (h : enc dom m = enc dom m') : m = m' := by
  rcases Nat.eq_zero_or_pos L with rfl | hL0
  · exact Subsingleton.elim _ _
  apply (degreeLTEquiv F L).symm.injective
  apply Subtype.ext
  apply eq_of_natDegree_lt_card_of_eval_eq _ _ dom.injective
  · intro j
    have := congrFun h j
    rw [enc_eq_evalOnPoints, enc_eq_evalOnPoints] at this
    exact this
  · rw [Fintype.card_fin]
    exact max_lt ((natDegree_lt_of_mem ((degreeLTEquiv F L).symm m).2 hL0).trans_le hL)
      ((natDegree_lt_of_mem ((degreeLTEquiv F L).symm m').2 hL0).trans_le hL)

theorem enc_add_mul (m m' : Fin L → F) (β : F) :
    enc dom (fun i => m i + β * m' i) = fun j => enc dom m j + β * enc dom m' j := by
  funext j
  simp only [enc, add_mul, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]

end Code

/-! ## Distance -/

section Distance

variable [Fintype F] [DecidableEq F]

open Code ProximityGap

omit [Fintype F] in
/-- Agreement on `(1 − δ)·N` positions with a codeword puts a word within relative distance `δ` of the code. -/
theorem relDist_le_of_agree {N L : ℕ} [NeZero N] (dom : Fin N ↪ F) (δ : ℝ≥0) {u v : Fin N → F}
    (hv : v ∈ ReedSolomon.code dom L) (h : Agree δ u v) :
    δᵣ(u, (ReedSolomon.code dom L : Set (Fin N → F))) ≤ δ := by
  obtain ⟨S, hS, hSv⟩ := h
  have h1 : (relHammingDist u v : ℝ≥0) ≤ δ := by
    rw [relCloseToWord_iff_exists_agreementCols]
    refine ⟨S, ?_, fun j => ⟨hSv j, fun hne hj => hne (hSv j hj)⟩⟩
    rw [relDist_floor_bound_iff_complement_bound]
    simpa using hS
  calc δᵣ(u, (ReedSolomon.code dom L : Set (Fin N → F))) ≤ (relHammingDist u v : ℝ≥0∞) :=
        relDistFromCode_le_relDist_to_mem u v hv
    _ ≤ δ := by exact_mod_cast h1

/-- **BCIKS20 in the unique-decoding regime, as a coin bound.** If two words are not jointly `δ`-close to the code, a
uniform `z` puts `U₀ + z·U₁` within `δ` of a codeword with probability at most `N/|F|`. -/
theorem prCoin_close_le {N L : ℕ} [NeZero N] (dom : Fin N ↪ F) (δ : ℝ≥0)
    (hδ : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom L : Set (Fin N → F)))
    (U : Fin 2 → Fin N → F) (hU : ¬ jointAgreement (ReedSolomon.code dom L : Set (Fin N → F)) δ U) :
    prCoin (fun z : F => ∃ v ∈ ReedSolomon.code dom L, Agree δ (fun j => U 0 j + z * U 1 j) v) ≤
      (N : ℝ≥0∞) / Fintype.card F := by
  classical
  let _ : SampleableType F := SampleableType.ofFintype F
  have hca := RS_correlatedAgreement_affineLines_uniqueDecodingRegime (deg := L) (domain := dom) hδ
  have hle : Pr{let z ← $ᵗ F}[δᵣ(U 0 + z • U 1, (ReedSolomon.code dom L : Set (Fin N → F))) ≤ δ] ≤
      (errorBound δ L dom : ℝ≥0∞) := not_lt.1 fun hgt => hU (hca U hgt)
  rw [errorBound_eq_n_div_q_of_le_relUDR hδ, SampleableType.prEvent_uniformSample, ← prCoin_eq_card,
    Fintype.card_fin] at hle
  refine le_trans (prCoin_mono fun z hz => ?_) (hle.trans (le_of_eq ?_))
  · obtain ⟨v, hv, hz⟩ := hz
    have hU' : U 0 + z • U 1 = fun j => U 0 j + z * U 1 j := by
      funext j
      simp
    rw [hU']
    exact relDist_le_of_agree dom δ hv hz
  · rw [ENNReal.coe_div (by exact_mod_cast Fintype.card_ne_zero)]
    simp

omit [Fintype F] [DecidableEq F] in
/-- The unique-decoding radius of the pads code: `2δN ≤ N − L`. -/
theorem udr_bound {N L : ℕ} [NeZero L] [DecidableEq F] (dom : Fin N ↪ F) (hL : L ≤ N) (δ : ℝ≥0)
    (hδ : δ ≤ relativeUniqueDecodingRadius (ReedSolomon.code dom L : Set (Fin N → F))) :
    2 * (δ : ℝ) * N ≤ N - L := by
  have hN : (0 : ℝ) < N := by
    have := NeZero.ne L
    exact_mod_cast (by omega : 0 < N)
  unfold relativeUniqueDecodingRadius at hδ
  rw [ReedSolomon.dist_eq_of_le (by simpa using hL), Fintype.card_fin, Nat.cast_add, Nat.cast_one,
    add_tsub_cancel_right] at hδ
  have h' : (δ : ℝ) ≤ ((N - L : ℕ) : ℝ) / 2 / N := by exact_mod_cast hδ
  rw [Nat.cast_sub hL, div_div, le_div_iff₀ (by positivity)] at h'
  linarith

omit [DecidableEq F] in
theorem card_le_of_real {N a : ℕ} {δ : ℝ≥0} (hδ1 : δ ≤ 1) (h : (a : ℝ) ≤ (1 - (δ : ℝ)) * N) :
    (a : ℝ≥0) ≤ (1 - δ) * N := by
  rw [← NNReal.coe_le_coe]
  push_cast [NNReal.coe_sub hδ1]
  exact h

omit [DecidableEq F] in
theorem real_le_of_card {N a : ℕ} {δ : ℝ≥0} (hδ1 : δ ≤ 1) (h : (1 - δ) * (N : ℝ≥0) ≤ a) :
    (1 - (δ : ℝ)) * N ≤ a := by
  have := NNReal.coe_le_coe.2 h
  push_cast [NNReal.coe_sub hδ1] at this
  exact this

omit [Fintype F] in
/-- In the unique-decoding regime a word is `δ`-close to at most one codeword. -/
theorem agree_unique {N L : ℕ} (dom : Fin N ↪ F) (hL : L ≤ N) (δ : ℝ≥0) (hδ1 : δ ≤ 1)
    (hud : 2 * (δ : ℝ) * N ≤ N - L) {u : Fin N → F} {m m' : Fin L → F}
    (h1 : Agree δ u (enc dom m)) (h2 : Agree δ u (enc dom m')) : m = m' := by
  classical
  obtain ⟨S₁, hS₁, hu₁⟩ := h1
  obtain ⟨S₂, hS₂, hu₂⟩ := h2
  apply enc_injective dom hL
  have hr₁ := real_le_of_card hδ1 hS₁
  have hr₂ := real_le_of_card hδ1 hS₂
  have hU : (S₁ ∪ S₂).card ≤ N := by simpa using Finset.card_le_univ (S₁ ∪ S₂)
  have hsum := Finset.card_union_add_card_inter S₁ S₂
  have hI : L ≤ (S₁ ∩ S₂).card := by
    have : (L : ℝ) ≤ (S₁ ∩ S₂).card := by
      have h' : ((S₁ ∪ S₂).card : ℝ) + (S₁ ∩ S₂).card = S₁.card + S₂.card := by exact_mod_cast hsum
      have hU' : ((S₁ ∪ S₂).card : ℝ) ≤ N := by exact_mod_cast hU
      nlinarith
    exact_mod_cast this
  exact ReedSolomon.eq_of_agree_of_card_le (enc_mem dom m) (enc_mem dom m') hI fun j hj => by
    rw [← hu₁ j (Finset.mem_inter.1 hj).1, hu₂ j (Finset.mem_inter.1 hj).2]

end Distance

end Veil
