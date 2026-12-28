import Proofs.Constructions.Poub.RefinesSession
import Proofs.Flock.Claims.Sampling.Select.Bounds
import Proofs.Spot.Sampling.Work

/-!
# PoUB: the deployed draw is fair, and the library's headline at the deployed scheme

`samplerFair`: over every value of the 32,832 bytes a close releases (`COIN_eq`), the deployed draw misses a set of more
than 2.71% of a window's receipts at no more than `2^-40` of them. The draw rejects rather than reduces, so it has no
bias to add; a draw that runs out fails its window and misses nothing. It is the proof layer's `one_bound`, counted.

`deployed_headline`: the library's `headline` there, with no hypothesis left.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session
open _root_.Constructions

/-- A close releases 513 coins of 64 bytes. -/
theorem COIN_eq : COIN = 32832 := by
  rw [COIN_def]
  decide +kernel

/-- Every closing word: the strings of `COIN` bytes, as numbers. -/
def closingWords : List ℕ := List.range (2 ^ (8 * COIN))

open Classical in
theorem hits_range (n : ℕ) (P : ℕ → Prop) : Verity.hits (List.range n) P = ((Finset.range n).filter P).card := by
  unfold Verity.hits
  rw [List.countP_eq_length_filter]
  simp only [Finset.card, Finset.filter_val, Finset.range_val, Multiset.range, Multiset.filter_coe, Multiset.coe_card]

/-- The closing word whose bytes are `src`. -/
theorem coinOf_equiv (src : Fin COIN → Fin 256) : coinOf (finFunctionFinEquiv src).val = Properties.Spot.bytesOf src := by
  unfold coinOf
  congr 1
  funext i
  have := congrFun (finFunctionFinEquiv.symm_apply_apply src) i
  rw [← this]
  exact Fin.ext (finFunctionFinEquiv_symm_apply_val _ _).symm

/-- The count of closing words with a property of their bytes, as the claims' probability over the bytes. -/
theorem hits_words (P : ByteArray → Prop) :
    (Verity.hits (List.range (256 ^ COIN)) fun n => P (coinOf n) : ℝ) =
      Claims.Pr (fun src : Fin COIN → Fin 256 => P (Properties.Spot.bytesOf src)) * (256 ^ COIN : ℕ) := by
  classical
  have hcard : Verity.hits (List.range (256 ^ COIN)) (fun n => P (coinOf n)) =
      (Finset.univ.filter fun src : Fin COIN → Fin 256 => P (Properties.Spot.bytesOf src)).card := by
    rw [hits_range]
    symm
    refine Finset.card_bij (fun src _ => (finFunctionFinEquiv src).val) (fun src h => ?_) (fun a _ b _ h => ?_)
      fun n h => ?_
    · simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_range] at h ⊢
      exact ⟨(finFunctionFinEquiv src).isLt, by rwa [coinOf_equiv]⟩
    · exact finFunctionFinEquiv.injective (Fin.ext h)
    · simp only [Finset.mem_filter, Finset.mem_range] at h
      refine ⟨finFunctionFinEquiv.symm ⟨n, h.1⟩, ?_, by simp only [Equiv.apply_symm_apply]⟩
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      rw [← coinOf_equiv]
      simpa only [Equiv.apply_symm_apply] using h.2
  have hpos : ((256 ^ COIN : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (pow_ne_zero _ (by norm_num))
  have hall : Fintype.card (Fin COIN → Fin 256) = 256 ^ COIN := by
    rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]
  unfold Claims.Pr Claims.prUniform
  rw [hall, div_mul_cancel₀ _ hpos, hcard]

/-- A draw of 1,024 of `U`, or of all, lands outside a set of more than 2.71% of them with probability at most `2^-40`. -/
theorem miss_le {U w : ℕ} (many : 271 * U < 10000 * w) (le : w ≤ U) :
    ((U - w).choose (min 1024 U) : ℝ) / (U.choose (min 1024 U) : ℝ) ≤ 1 / 2 ^ 40 := by
  have hU : 0 < U := by omega
  by_cases h : U ≤ 1024
  · rw [min_eq_right h, Nat.choose_eq_zero_of_lt (by omega)]
    simp only [Nat.cast_zero, zero_div]
    positivity
  · have hk : min 1024 U = 1024 := min_eq_left (by omega)
    rw [hk]
    have h1 : ((U - w).choose 1024 : ℝ) / (U.choose 1024 : ℝ) ≤ (((U - w : ℕ) : ℝ) / U) ^ 1024 := by
      exact_mod_cast NNReal.coe_le_coe.2 (Spot.Sampling.SamplingDesign.choose_div_le_pow (m := w) (by omega) hU)
    have h2 : ((U - w : ℕ) : ℝ) / U ≤ 9730 / 10000 := by
      rw [div_le_div_iff₀ (by exact_mod_cast hU) (by norm_num)]
      have : (U - w) * 10000 ≤ 9730 * U := by omega
      exact_mod_cast this
    have h3 : (9730 / 10000 : ℝ) ^ 1024 ≤ 1 / 2 ^ 40 := by
      rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
      have := (Nat.cast_le (α := ℝ)).2 PoUB.pow_point
      rwa [Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_one] at this
    exact h1.trans ((pow_le_pow_left₀ (by positivity) h2 _).trans h3)

/-- **The deployed draw is fair.** COUNT over the closing words, each the bytes of one close; no assumption. -/
theorem samplerFair (reg : P2.Registration) (plan : Plan) (width : ℕ) (D : PoUB.Session) (samples : D.samples = 1024) :
    PoUB.Fair (scheme reg plan width) D closingWords 271 10000 1 (2 ^ 40) := by
  classical
  intro U _ bad out many
  set W := (Finset.range U).filter bad with hW
  rw [hits_range, ← hW] at many
  have hsub : W ⊆ Finset.range U := Finset.filter_subset _ _
  have hle : W.card ≤ U := by simpa using Finset.card_le_card hsub
  have hword : (2 : ℕ) ^ (8 * COIN) = 256 ^ COIN := by rw [pow_mul]; norm_num
  let P : ByteArray → Prop := fun b => ∃ us read,
    Spot.Draw.sampleUnits (.subset (min 1024 U)) U b = .ok (us, read) ∧ ∀ u ∈ W, u ∉ us
  have hmiss : Verity.hits closingWords
      (fun n => ∀ u ∈ (scheme reg plan width).sample (PoUB.read (scheme reg plan width) n) U D.samples, ¬ bad u) ≤
      Verity.hits (List.range (256 ^ COIN)) fun n => P (coinOf n) := by
    unfold closingWords
    rw [hword]
    refine PoUB.hits_mem _ _ _ fun n hn h => ?_
    have hr : PoUB.read (scheme reg plan width) n = n :=
      PoUB.unword_word (8 * COIN) n (hword ▸ List.mem_range.1 hn)
    rw [hr, scheme_sample, samples] at h
    cases hd : Spot.Draw.sampleUnits (.subset (min 1024 U)) U (coinOf n) with
    | error w =>
      have : draws n U 1024 = [U] := by unfold draws; rw [hd]
      rw [this] at h
      exact absurd (out U le_rfl) (h U (by simp))
    | ok x =>
      obtain ⟨us, read⟩ := x
      rw [draws_ok hd] at h
      exact ⟨us, read, hd, fun u hu hm => h u (by simpa using hm) (Finset.mem_filter.1 hu).2⟩
  have hp : Claims.Pr (fun src : Fin COIN → Fin 256 => P (Properties.Spot.bytesOf src)) ≤ 1 / 2 ^ 40 :=
    ((Properties.Spot.SecurityProofs.one_bound U W hsub COIN).1 _ (min_le_right _ _)).trans (miss_le many hle)
  have hN : (0 : ℝ) ≤ ((256 ^ COIN : ℕ) : ℝ) := Nat.cast_nonneg _
  have hreal : (Verity.hits (List.range (256 ^ COIN)) (fun n => P (coinOf n)) : ℝ) * 2 ^ 40 ≤ ((256 ^ COIN : ℕ) : ℝ) := by
    rw [hits_words]
    calc _ ≤ (1 / 2 ^ 40 * ((256 ^ COIN : ℕ) : ℝ)) * 2 ^ 40 :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hp hN) (by positivity)
      _ = _ := by field_simp
  have hlen : closingWords.length = 256 ^ COIN := by unfold closingWords; rw [List.length_range, hword]
  rw [hlen, one_mul]
  refine (Nat.mul_le_mul_right _ hmiss).trans ?_
  have : ((Verity.hits (List.range (256 ^ COIN)) (fun n => P (coinOf n)) * 2 ^ 40 : ℕ) : ℝ) ≤ ((256 ^ COIN : ℕ) : ℝ) := by
    rw [Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
    exact hreal
  exact Nat.cast_le.1 this

/-- **The library's headline at the deployed scheme and session.** COUNT over the coins of the library's graph, each
closing coin every string of a close's 32,832 bytes, for any one strategy of that graph: the runs accepted while more
than 2.71% of the session's receipts are wrong are at most `2^-40` of the runs, once for the six windows. It has no
hypothesis. `refines` puts a deployed accept's messages among the words this check accepts; that a deployed prover is a
strategy of the graph (its roots sent before the closing coin leaves) is not a statement here. -/
theorem deployed_headline (c : P2Protocol.Commitment) (width : ℕ) (σ : Rounds.Execution.Strategy) (Cs : List (List ℕ))
    (long : Cs.length = 2 * (session c).windows + 1)
    (closing : ∀ t < (session c).windows, Cs.getD (2 * t + 2) [] = closingWords) :
    Verity.hits (PoUB.vectors Cs) (fun v =>
        PoUB.verdict (scheme c.held.reg c.held.plan width) (session c) σ (PoUB.coinsOf v) = some [true] ∧
      271 * ((List.range (session c).windows).map
          (PoUB.receiptsOf (scheme c.held.reg c.held.plan width) (session c) σ v)).sum <
        10000 * ((List.range (session c).windows).map
          (PoUB.wrong (scheme c.held.reg c.held.plan width) (session c) σ Cs v)).sum) * 2 ^ 40 ≤
      (PoUB.vectors Cs).length := by
  have := PoUB.headline (scheme c.held.reg c.held.plan width) (session c) σ Cs 271 10000 1 (2 ^ 40) long
    fun t lt => by rw [closing t lt]; exact samplerFair _ _ _ _ rfl
  rwa [one_mul] at this

end Verity.Constructions.Poub.Library
