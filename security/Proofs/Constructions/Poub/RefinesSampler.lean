import Proofs.Constructions.Poub.RefinesSession
import Proofs.Core.Game.Trials
import Proofs.Flock.Claims.Sampling.Select.Bounds
import Proofs.Spot.Sampling.Work

/-!
# PoUB: the deployed draw is fair, and the library's headline at the deployed scheme

`sampler_misses`: over every value of the 32,832 bytes a close releases, the deployed draw misses a set of a window's
receipts at no more than its miss share of them; `samplerFair`: at more than 2.71% of the receipts, at most `2^-40`. `deployed_headline`: the library's `headline` there, no hypothesis left.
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

theorem closingWords_eq : closingWords = List.range (256 ^ COIN) := by
  unfold closingWords; rw [pow_mul]; norm_num

open Classical in
theorem hits_range (n : ℕ) (P : ℕ → Prop) : Verity.hits (List.range n) P = ((Finset.range n).filter P).card := by
  unfold Verity.hits
  rw [List.countP_eq_length_filter]
  simp only [Finset.card, Finset.filter_val, Finset.range_val, Multiset.range, Multiset.filter_coe, Multiset.coe_card]

open Classical in
/-- A count over a list that holds each value of an injective `e` once, and nothing else, is one over `e`'s space. -/
theorem hits_eq_card {Ω C : Type} [Fintype Ω] {e : Ω → C} {l : List C} (inj : Function.Injective e) (mem : ∀ ω, e ω ∈ l)
    (len : l.length ≤ Fintype.card Ω) (P : C → Prop) :
    Verity.hits l P = (Finset.univ.filter fun ω => P (e ω)).card := by
  have perm : (Verity.trials e).Perm l :=
    (List.subperm_of_subset ((Finset.nodup_toList _).map inj) fun v m => by
      obtain ⟨ω, -, rfl⟩ := List.mem_map.1 m; exact mem ω).perm_of_length_le (len.trans_eq (Verity.trials_length e).symm)
  have h := Verity.hits_trials e P
  rw [← Finset.natCast_card_filter] at h
  rw [← Nat.cast_injective h]
  exact (perm.countP_eq _).symm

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
    (Verity.hits closingWords fun n => P (coinOf n) : ℝ) =
      Claims.Pr (fun src : Fin COIN → Fin 256 => P (Properties.Spot.bytesOf src)) * closingWords.length := by
  classical
  have card : Fintype.card (Fin COIN → Fin 256) = 256 ^ COIN := by
    rw [Fintype.card_fun, Fintype.card_fin, Fintype.card_fin]
  have hpos : ((256 ^ COIN : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (pow_ne_zero _ (by norm_num))
  rw [closingWords_eq, List.length_range, hits_eq_card (e := fun src : Fin COIN → Fin 256 => (finFunctionFinEquiv src).val)
    (fun a b h => finFunctionFinEquiv.injective (Fin.ext h)) (fun src => List.mem_range.2 (finFunctionFinEquiv src).isLt)
    (by rw [List.length_range, card])]
  simp only [coinOf_equiv]
  unfold Claims.Pr Claims.prUniform
  rw [card, div_mul_cancel₀ _ hpos]

/-- **The sampler's miss share on the coins `C`**: a set of `w` of a window's `U` receipts, and every number from `U` on,
is missed at no more than `μ U w` of them. -/
def Misses (S : PoUB.Scheme) (D : PoUB.Params) (μ : ℕ → ℕ → ℝ) (C : List ℕ) : Prop :=
  ∀ U ≤ D.cap, ∀ bad : ℕ → Prop, (∀ u, U ≤ u → bad u) →
    (Verity.hits C (fun c => ∀ u ∈ S.sample (PoUB.read S c) U D.samples, ¬ bad u) : ℝ) ≤
      μ U (Verity.hits (List.range U) bad) * C.length

/-- The miss share of the deployed draw: `d = min(1024, U)` distinct receipts, each of the `U - w` right ones. -/
noncomputable def missShare (U w : ℕ) : ℝ :=
  if min 1024 U ≤ U - w then (((U - w : ℕ) : ℝ) / U) ^ min 1024 U else 0

theorem missShare_nonneg (U w : ℕ) : 0 ≤ missShare U w := by
  unfold missShare
  split <;> positivity

theorem choose_le_share {U w : ℕ} (le : w ≤ U) :
    ((U - w).choose (min 1024 U) : ℝ) / (U.choose (min 1024 U) : ℝ) ≤ missShare U w := by
  unfold missShare
  split
  · rename_i h
    rcases Nat.eq_zero_or_pos U with rfl | hU
    · simp
    · exact_mod_cast NNReal.coe_le_coe.2
        (Spot.Sampling.SamplingDesign.choose_div_le_pow (n := U) (m := w) (k := min 1024 U) (min_le_right _ _) hU)
  · rename_i h
    rw [Nat.choose_eq_zero_of_lt (by omega)]
    simp

/-- The miss share of more than 2.71% of a window's receipts is at most `2^-40`. -/
theorem missShare_le {U w : ℕ} (many : 271 * U < 10000 * w) (le : w ≤ U) : missShare U w ≤ 1 / 2 ^ 40 := by
  unfold missShare
  split
  · rename_i h
    have hU : 0 < U := by omega
    rw [show min 1024 U = 1024 by omega]
    have h2 : ((U - w : ℕ) : ℝ) / U ≤ 9730 / 10000 := by
      rw [div_le_div_iff₀ (by exact_mod_cast hU) (by norm_num)]
      have : (U - w) * 10000 ≤ 9730 * U := by omega
      exact_mod_cast this
    have h3 : (9730 / 10000 : ℝ) ^ 1024 ≤ 1 / 2 ^ 40 := by
      rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
      have := (Nat.cast_le (α := ℝ)).2 PoUB.pow_point
      rwa [Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_pow, Nat.cast_pow, Nat.cast_one] at this
    exact (pow_le_pow_left₀ (by positivity) h2 _).trans h3
  · positivity

/-- **The deployed draw misses a set at no more than its miss share.** COUNT over the closing words, each the bytes of one
close; no assumption. -/
theorem sampler_misses (reg : P2.Registration) (plan : Plan) (width : ℕ) (D : PoUB.Params)
    (samples : D.samples = 1024) :
    Misses (scheme reg plan width) D missShare closingWords := by
  classical
  intro U _ bad out
  set W := (Finset.range U).filter bad with hW
  rw [hits_range U, ← hW]
  have hsub : W ⊆ Finset.range U := Finset.filter_subset _ _
  have hle : W.card ≤ U := by simpa using Finset.card_le_card hsub
  let Q : ByteArray → Prop := fun b => ∃ us read,
    Spot.Draw.sampleUnits (.subset (min 1024 U)) U b = .ok (us, read) ∧ ∀ u ∈ W, u ∉ us
  have hmiss : Verity.hits closingWords
      (fun n => ∀ u ∈ (scheme reg plan width).sample (PoUB.read (scheme reg plan width) n) U D.samples, ¬ bad u) ≤
      Verity.hits closingWords fun n => Q (coinOf n) := by
    refine PoUB.hits_mem _ _ _ fun n hn h => ?_
    have hr : PoUB.read (scheme reg plan width) n = n :=
      PoUB.unword_word (8 * COIN) n (by unfold closingWords at hn; exact List.mem_range.1 hn)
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
  have hp : Claims.Pr (fun src : Fin COIN → Fin 256 => Q (Properties.Spot.bytesOf src)) ≤ missShare U W.card :=
    ((Properties.Spot.SecurityProofs.one_bound U W hsub COIN).1 _ (min_le_right _ _)).trans (choose_le_share hle)
  refine (Nat.cast_le.2 hmiss).trans ?_
  rw [hits_words]
  exact mul_le_mul_of_nonneg_right hp (Nat.cast_nonneg _)

/-- **The deployed draw is fair**: `sampler_misses` at the point, where the miss share is at most `2^-40`. -/
theorem samplerFair (reg : P2.Registration) (plan : Plan) (width : ℕ) (D : PoUB.Params) (samples : D.samples = 1024) :
    PoUB.Fair (scheme reg plan width) D closingWords 271 10000 1 (2 ^ 40) := by
  intro U cap bad out many
  have h := (sampler_misses reg plan width D samples U cap bad out).trans (mul_le_mul_of_nonneg_right
    (missShare_le many ((PoUB.hits_le_length _ _).trans (by simp))) (Nat.cast_nonneg _))
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)] at h
  exact_mod_cast h

/-- **The library's headline at the deployed scheme and session.** COUNT over the coins of the library's graph, for any one
prover of it: the runs accepted with more than 2.71% of the receipts wrong are at most `2^-40` of all. No hypothesis.
For any deployed prover: `deployed_point` (`RefinesCount.lean`). -/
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
