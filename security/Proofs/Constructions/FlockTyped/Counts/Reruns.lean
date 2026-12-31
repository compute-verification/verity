module

public import Proofs.Constructions.FlockTyped.Counts.Draws
public import Mathlib.Analysis.SpecialFunctions.Exp

/-! A fresh draw and n reruns drawn alike: the draws on which the fresh one is in an event and no rerun is number a
share p(1−p)ⁿ ≤ 1/(e·n) (`fresh_alone`); over D events, a share D/(e·n) (`fresh_alone_any`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity
open Constructions.Common (hits_map sum_two hits_compl hits_all_good seqs length_seqs)

variable {A : Type}

/-- p(1−p)ⁿ·e·n ≤ 1 at p = k/N, in counts: k(N−k)ⁿ·e·n ≤ Nⁿ⁺¹. -/
theorem share_le (k N n : ℕ) (le : k ≤ N) (pos : 0 < n) :
    ((k : ℝ) * ((N : ℝ) - k) ^ n) * (Real.exp 1 * n) ≤ (N : ℝ) ^ (n + 1) := by
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · obtain rfl : k = 0 := by omega
    simp
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  set p : ℝ := k / N with hp
  have p0 : 0 ≤ p := by positivity
  have p1 : p ≤ 1 := by rw [hp, div_le_one N0]; exact_mod_cast le
  have kp : (k : ℝ) = p * N := by rw [hp]; field_simp
  have lhs : ((k : ℝ) * ((N : ℝ) - k) ^ n) * (Real.exp 1 * n) =
      (p * (1 - p) ^ n * (Real.exp 1 * n)) * (N : ℝ) ^ (n + 1) := by
    rw [kp, show (N : ℝ) - p * N = N * (1 - p) by ring, mul_pow]; ring
  rw [lhs]
  refine mul_le_of_le_one_left (by positivity) ?_
  have one : (1 - p) ^ n ≤ Real.exp (-(p * n)) := by
    rw [show -(p * n) = n * (-p) by ring, Real.exp_nat_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp (-p)]) n
  have top : p * n * Real.exp (-(p * n)) * Real.exp 1 ≤ 1 := by
    have := Real.add_one_le_exp (p * n - 1)
    rw [mul_assoc, ← Real.exp_add]
    have e : Real.exp (-(p * n) + 1) * Real.exp (p * n - 1) = 1 := by rw [← Real.exp_add]; simp
    have pos' : 0 < Real.exp (-(p * n) + 1) := Real.exp_pos _
    nlinarith
  calc p * (1 - p) ^ n * (Real.exp 1 * n) ≤ p * Real.exp (-(p * n)) * (Real.exp 1 * n) := by
        gcongr
    _ = p * n * Real.exp (-(p * n)) * Real.exp 1 := by ring
    _ ≤ 1 := top

/-- The fresh draw in O and no rerun in O: |O|·|not O|ⁿ of the draws. -/
theorem hits_fresh_alone (X : List A) (O : A → Prop) (n : ℕ) :
    hits (Transfer.pairs X (seqs X n)) (fun d => O d.1 ∧ ∀ y ∈ d.2, ¬O y) =
      hits X O * hits X (fun a => ¬O a) ^ n := by
  unfold Transfer.pairs
  rw [hits.rows]
  have := sum_two O (fun a => hits (seqs X n) fun l => O a ∧ ∀ y ∈ l, ¬O y) (hits X (fun a => ¬O a) ^ n) 0 X
    (fun a _ h => by simp only [h, true_and]; exact hits_all_good X (fun a => ¬O a) n)
    (fun a _ h => hits.zero _ fun _ _ g => h g.1)
  simpa using this

/-- **The fresh draw alone in an event**: at most a share 1/(e·n) of the draws. -/
theorem fresh_alone (X : List A) (O : A → Prop) (n : ℕ) (pos : 0 < n) :
    (hits (Transfer.pairs X (seqs X n)) (fun d => O d.1 ∧ ∀ y ∈ d.2, ¬O y) : ℝ) * (Real.exp 1 * n) ≤
      (Transfer.pairs X (seqs X n)).length := by
  have len : (Transfer.pairs X (seqs X n)).length = X.length ^ (n + 1) := by
    simp [Transfer.pairs, List.length_flatMap, length_seqs, pow_succ, Nat.mul_comm]
  have compl := hits_compl X O
  rw [hits_fresh_alone, len]
  have := share_le (hits X O) X.length n (by omega) pos
  rw [show ((X.length : ℝ) - hits X O) = (hits X (fun a => ¬O a) : ℕ) by
    rw [← compl]; push_cast; ring] at this
  push_cast
  exact this

/-- **Over D events**: if each event draw is the fresh draw alone in one of D events, the event draws are at most a
    share D/(e·n). -/
theorem fresh_alone_any (X : List A) (n D : ℕ) (pos : 0 < n) (O : ℕ → A → Prop) (L : A × List A → Prop)
    (cover : ∀ d ∈ Transfer.pairs X (seqs X n), L d → ∃ q < D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y) :
    (hits (Transfer.pairs X (seqs X n)) L : ℝ) ≤ D / (Real.exp 1 * n) * (Transfer.pairs X (seqs X n)).length := by
  set W := Transfer.pairs X (seqs X n)
  have en : 0 < Real.exp 1 * n := by positivity
  have sub : hits W L ≤ hits W fun d => ∃ q ∈ List.range D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y :=
    hits.mono_mem W fun d m h => by
      obtain ⟨q, lt, h⟩ := cover d m h
      exact ⟨q, List.mem_range.mpr lt, h⟩
  have un := hits.union W (List.range D) (fun q d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y)
    (fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y) fun _ _ => le_refl _
  have each : ∀ q, (hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y : ℝ) ≤ W.length / (Real.exp 1 * n) := fun q =>
    (le_div_iff₀ en).mpr (fresh_alone X (O q) n pos)
  have sum : ((((List.range D).map fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y).sum : ℕ) : ℝ) ≤
      D * (W.length / (Real.exp 1 * n)) := by
    rw [Nat.cast_list_sum, List.map_map]
    have := List.sum_le_length_nsmul (((List.range D).map fun q => hits W fun d => O q d.1 ∧ ∀ y ∈ d.2, ¬O q y).map
      (Nat.cast : ℕ → ℝ)) (W.length / (Real.exp 1 * n)) (by simp only [List.mem_map]; rintro _ ⟨_, ⟨q, -, rfl⟩, rfl⟩; exact each q)
    simpa [List.map_map] using this
  calc (hits W L : ℝ) ≤ (hits W fun d => ∃ q ∈ List.range D, O q d.1 ∧ ∀ y ∈ d.2, ¬O q y : ℕ) := by exact_mod_cast sub
    _ ≤ _ := by exact_mod_cast un
    _ ≤ D * (W.length / (Real.exp 1 * n)) := sum
    _ = D / (Real.exp 1 * n) * W.length := by ring

end Constructions.FlockTyped
