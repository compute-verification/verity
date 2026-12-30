import Proofs.Constructions.FlockTyped.Counts.Draws
import Proofs.Constructions.FlockTyped.Algebra.EqualityWeights
import Proofs.Constructions.FlockTyped.Algebra.Sums
import Mathlib.Algebra.Polynomial.Roots

/-! How many coins, or draws of coins, a nonzero form vanishes at: a polynomial of one coin, a multilinear sum, the
equality weights' sum and a linear form. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity Finset

variable {F : Type} [Field F]

/-- A nonzero polynomial of degree at most d vanishes at no more than d distinct coins. -/
theorem hits_roots (elements : List F) (nodup : elements.Nodup) (q : F[X]) (nz : q ≠ 0) (d : ℕ)
    (deg : q.natDegree ≤ d) (P : F → Prop) (root : ∀ e, P e → q.eval e = 0) : hits elements P ≤ d := by
  classical
  unfold hits
  rw [List.countP_eq_length_filter, ← List.toFinset_card_of_nodup (nodup.filter _)]
  calc _ ≤ q.roots.toFinset.card := Finset.card_le_card fun e he => by
          rw [Multiset.mem_toFinset, mem_roots nz]
          exact root e (by simpa using (List.mem_filter.mp (List.mem_toFinset.mp he)).2)
    _ ≤ q.roots.card := Multiset.toFinset_card_le _
    _ ≤ q.natDegree := card_roots' _
    _ ≤ d := deg

/-- A nonzero affine form vanishes at no more than one coin. -/
theorem hits_affine (elements : List F) (nodup : elements.Nodup) (u w : F) (nz : ¬ (u = 0 ∧ w = 0)) :
    hits elements (fun e => u * e + w = 0) ≤ 1 := by
  classical
  refine hits_roots elements nodup (C u * X + C w) (fun h => nz ?_) 1 natDegree_linear_le _ fun e h => by simpa using h
  have c0 := congrArg (coeff · 0) h
  have c1 := congrArg (coeff · 1) h
  simp [coeff_X, coeff_C] at c0 c1
  exact ⟨c1, c0⟩

/-- A nonzero polynomial of degree at most 2 vanishes at no more than 2 distinct coins. -/
theorem hits_quadratic (elements : List F) (nodup : elements.Nodup) (α β γ : F) (nz : ¬ (α = 0 ∧ β = 0 ∧ γ = 0)) :
    hits elements (fun e => α * e ^ 2 + β * e + γ = 0) ≤ 2 := by
  refine hits_roots elements nodup (C α * X ^ 2 + C β * X + C γ) (fun h => nz ?_) 2 natDegree_quadratic_le _
    fun e h => by simpa using h
  have c0 := congrArg (coeff · 0) h
  have c1 := congrArg (coeff · 1) h
  have c2 := congrArg (coeff · 2) h
  simp [coeff_X_pow, coeff_X, coeff_C] at c0 c1 c2
  exact ⟨c2, c1, c0⟩

/-- No more than one draw of a coin is 1. -/
theorem hits_one_coin (elements : List F) (nodup : elements.Nodup) : hits elements (fun e => e = 1) ≤ 1 :=
  Nat.le_trans (hits.mono elements fun e h => show 1 * e + -1 = 0 by rw [h]; ring)
    (hits_affine elements nodup 1 (-1) fun h => one_ne_zero h.1)

/-- At most one draw of a coin is 0. -/
theorem hits_zero_coin (elements : List F) (nodup : elements.Nodup) : hits elements (fun e => e = 0) ≤ 1 :=
  Nat.le_trans (hits.mono elements fun e h => show 1 * e + 0 = 0 by rw [h]; ring)
    (hits_affine elements nodup 1 0 fun h => one_ne_zero h.1)

/-- Some coordinate of a draw of n coins is 1 on at most n·|elements|^(n−1) of the draws. -/
theorem hits_outer (elements : List F) (nodup : elements.Nodup) (n : ℕ) :
    hits (draws elements n) (fun o => ∃ i, o i = 1) ≤ n * elements.length ^ (n - 1) := by
  refine Nat.le_trans (hits.mono _ fun o ⟨i, h⟩ => ⟨i, List.mem_finRange i, h⟩)
    (Nat.le_trans (hits.union _ (List.finRange n) (fun i o => o i = 1) (fun _ => 1 * elements.length ^ (n - 1))
      fun i _ => hits_coin elements 1 n i (fun _ e => e = 1) (fun _ _ _ => rfl) fun _ => hits_one_coin elements nodup)
      (by simp))

/-- **A multilinear sum.** Φ n r d is the coefficients d against the n coins r, and at the first coin it splits into
the sum on the other coins of the coefficients `d (lo v) + e·(d (lo v) + d (hi v))`. If d is nonzero below 2^n, Φ
vanishes on at most n·|elements|^(n−1) of the draws. -/
theorem hits_multilinear (elements : List F) (nodup : elements.Nodup) (Φ : (n : ℕ) → (Fin n → F) → (ℕ → F) → F)
    (lo hi : ℕ → ℕ → ℕ) (base : ∀ r d, Φ 0 r d = d 0)
    (step : ∀ n e t d, Φ (n + 1) (Fin.cons e t) d = Φ n t fun v => d (lo n v) + e * (d (lo n v) + d (hi n v)))
    (cover : ∀ n j, j < 2 ^ (n + 1) → ∃ v < 2 ^ n, j = lo n v ∨ j = hi n v) :
    ∀ (n : ℕ) (d : ℕ → F) (j₀ : ℕ), j₀ < 2 ^ n → d j₀ ≠ 0 →
      hits (draws elements n) (fun r => Φ n r d = 0) ≤ n * elements.length ^ (n - 1)
  | 0, d, j₀, h, nz => by
    obtain rfl : j₀ = 0 := by simpa using h
    rw [hits.zero _ fun r _ e => nz ((base r d).symm.trans e)]
    exact Nat.zero_le _
  | n + 1, d, j₀, h, nz => by
    obtain ⟨v, hv, hj⟩ := cover n j₀ h
    let d' : F → ℕ → F := fun e v => d (lo n v) + e * (d (lo n v) + d (hi n v))
    let bad : F → Prop := fun e => ∀ v < 2 ^ n, d' e v = 0
    have few : hits elements bad ≤ 1 := by
      refine Nat.le_trans (hits.mono elements fun e h => ?_)
        (hits_affine elements nodup (d (lo n v) + d (hi n v)) (d (lo n v)) ?_)
      · have := h v hv; simp only [d'] at this; linear_combination this
      · rintro ⟨h1, h0⟩
        rcases hj with rfl | rfl
        · exact nz h0
        · exact nz (by linear_combination h1 - h0)
    have each : ∀ e, hits ((draws elements n).map fun t => Fin.cons e t) (fun r => Φ (n + 1) r d = 0) ≤
        n * elements.length ^ (n - 1) + hits (draws elements n) fun _ => bad e := by
      intro e
      rw [Common.hits_map]
      simp only [step]
      by_cases b : bad e
      · rw [hits.all (draws elements n) fun _ _ => b]
        exact Nat.le_trans (by unfold hits; exact List.countP_le_length) (Nat.le_add_left _ _)
      · simp only [bad, not_forall] at b
        obtain ⟨v', hv', ne⟩ := b
        exact Nat.le_trans (hits_multilinear elements nodup Φ lo hi base step cover n (d' e) v' hv' ne)
          (Nat.le_add_right _ _)
    rw [draws, hits.flatMap]
    refine Nat.le_trans (sum_le _ fun e _ => each e) ?_
    rw [Verity.sum_add, sum_const, sum_hits_const, length_draws]
    rcases n with _ | n
    · simpa using few
    · simp only [Nat.add_sub_cancel, pow_succ]
      nlinarith [Nat.zero_le (elements.length ^ n * elements.length)]

/-- The equality weights' sum against d, counted over the draws of the point, the first coordinate the low bit. -/
theorem hits_eqAt (elements : List F) (nodup : elements.Nodup) (n : ℕ) (d : ℕ → F) (j₀ : ℕ) (lt : j₀ < 2 ^ n)
    (nz : d j₀ ≠ 0) :
    hits (draws elements n) (fun r => ∑ u ∈ range (2 ^ n), eqAt r u * d u = 0) ≤ n * elements.length ^ (n - 1) := by
  refine hits_multilinear elements nodup (fun n r d => ∑ u ∈ range (2 ^ n), eqAt r u * d u) (fun _ v => 2 * v)
    (fun _ v => 2 * v + 1) (fun r d => by simp [eqAt_prod]) (fun n e t d => ?_) (fun n j h => ?_) n d j₀ lt nz
  · rw [pow_succ', sum_pairs]
    refine sum_congr rfl fun v _ => ?_
    rw [(eqAt_low _ v).1, (eqAt_low _ v).2]
    simp only [Fin.cons_zero, Fin.cons_succ]
    ring
  · exact ⟨j / 2, by rw [pow_succ] at h; omega, by omega⟩

/-- **A linear form in the coins.** If a has a nonzero entry, Σ_k a_k·γ_k = c holds on at most |elements|^(n−1) of the
    |elements|^n draws of γ. -/
theorem hits_linear (elements : List F) (nodup : elements.Nodup) (n : ℕ) (a : Fin n → F) (nz : ∃ k, a k ≠ 0) (c : F) :
    hits (draws elements n) (fun γ => ∑ k, a k * γ k = c) ≤ elements.length ^ (n - 1) := by
  classical
  let nonzero := Finset.univ.filter fun k => a k ≠ 0
  have hne : nonzero.Nonempty := by obtain ⟨k, hk⟩ := nz; exact ⟨k, by simp [nonzero, hk]⟩
  let k₀ := nonzero.max' hne
  have hk₀ : a k₀ ≠ 0 := by have := nonzero.max'_mem hne; simpa [nonzero] using this
  have after : ∀ k, k₀ < k → a k = 0 := fun k hk => by
    by_contra h
    exact absurd (nonzero.le_max' k (by simp [nonzero, h])) (not_le.mpr hk)
  let Q : (Fin n → F) → F → Prop := fun γ e =>
    a k₀ * e + ((∑ k, if k < k₀ then a k * γ k else 0) - c) = 0
  have key := hits_coin elements 1 n k₀ Q (fun γ γ' agree => by
      simp only [Q]
      refine funext fun e => ?_
      congr 3
      exact Finset.sum_congr rfl fun k _ => by split <;> simp_all)
    fun γ => hits_affine elements nodup _ _ fun h => hk₀ h.1
  refine Nat.le_trans (hits.mono _ fun γ h => ?_) (by simpa using key)
  simp only [Q]
  rw [← h]
  have : ∑ k, a k * γ k = (∑ k, if k < k₀ then a k * γ k else 0) + a k₀ * γ k₀ := by
    have single : a k₀ * γ k₀ = ∑ k, if k = k₀ then a k * γ k else 0 := by simp
    rw [single, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    rcases lt_trichotomy k k₀ with lt | rfl | gt
    · simp [lt, ne_of_lt lt]
    · simp
    · simp [not_lt.mpr gt.le, ne_of_gt gt, after k gt]
  rw [this]
  ring

end Constructions.FlockTyped
