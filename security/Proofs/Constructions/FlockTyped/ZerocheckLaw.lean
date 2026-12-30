import Proofs.Constructions.FlockTyped.LincheckPhase
import constructions.FlockTyped.Zerocheck
import Mathlib.Tactic.FieldSimp
import Mathlib.LinearAlgebra.Lagrange

/-! The zerocheck's law, at a field of characteristic 2: its rounds move the claim Σ eq(x, j)·a(j)·b(j) to a·b at the
coins, wherever no coordinate of x is 1. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

/-- The lowest coordinate of a point, at the even entry 2i and the odd one 2i + 1. -/
theorem eqAt_low {R : Type} [CommRing R] {n : ℕ} (x : Fin (n + 1) → R) (i : ℕ) :
    eqAt x (2 * i) = (1 + x 0) * eqAt (fun k => x k.succ) i ∧
      eqAt x (2 * i + 1) = x 0 * eqAt (fun k => x k.succ) i := by
  have split : ∀ u, eqAt x u = (if u.testBit 0 then x 0 else 1 + x 0) * eqAt (fun k => x k.succ) (u / 2) := fun u => by
    simp only [eqAt_prod, Fin.prod_univ_succ, Fin.val_zero, Fin.val_succ, Nat.testBit_succ]
    rfl
  rw [split, split]
  have h0 : (2 * i).testBit 0 = false := by simp [Nat.testBit_zero]
  have h1 : (2 * i + 1).testBit 0 = true := by simp [Nat.testBit_zero]
  rw [h0, h1, show 2 * i / 2 = i by omega, show (2 * i + 1) / 2 = i by omega]
  exact ⟨by simp, by simp⟩

theorem sum_pairs {R : Type} [CommRing R] (N : ℕ) (f : ℕ → R) : ∑ j ∈ range (2 * N), f j = ∑ i ∈ range N, (f (2 * i) + f (2 * i + 1)) := by
  induction N with
  | zero => simp
  | succ N ih => rw [show 2 * (N + 1) = 2 * N + 1 + 1 by ring, sum_range_succ, sum_range_succ, ih, sum_range_succ]; ring

/-- One round at a coordinate other than 1 moves the claim about 2·2^n entries to the claim about the halves. -/
theorem zerocheck_step (n : ℕ) (x : Fin (n + 1) → F) (hx : x 0 ≠ 1) (r : F) (a b : ℕ → F) :
    zerocheckRound (x 0) (sum (2 ^ (n + 1)) fun j => eqAt x j * (a j * b j))
        (zerocheckMessage (2 ^ n) (eqAt fun i => x i.succ) a b) r =
      sum (2 ^ n) fun j => eqAt (fun i => x i.succ) j * (halveLow r a j * halveLow r b j) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have unit : (1 + x 0) ≠ 0 := fun h => hx (by linear_combination h - two)
  have claim : (sum (2 ^ (n + 1)) fun j => eqAt x j * (a j * b j)) =
      (1 + x 0) * (sum (2 ^ n) fun j => eqAt (fun i => x i.succ) j * (a (2 * j) * b (2 * j))) +
        x 0 * sum (2 ^ n) fun j => eqAt (fun i => x i.succ) j * (a (2 * j + 1) * b (2 * j + 1)) := by
    simp only [sum_eq, pow_succ', sum_pairs, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [(eqAt_low x j).1, (eqAt_low x j).2]
    ring
  have zero : ∀ s₀ s₁ : F, ((1 + x 0) * s₀ + x 0 * s₁ + s₁ * x 0) * (1 + x 0)⁻¹ = s₀ := by
    intro s₀ s₁
    field_simp
    linear_combination (x 0 * s₁) * two
  simp only [zerocheckRound, zerocheckMessage, claim, zero]
  simp only [sum_eq, halveLow, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  linear_combination (eqAt (fun i => x i.succ) j * r * (a (2 * j + 1) * b (2 * j + 1))) * two

/-- **The zerocheck's rounds**: on the honest messages, wherever no coordinate is 1, the claim Σ eq(x, j)·a(j)·b(j)
ends at a·b, the tables folded at the coins. -/
theorem zerocheck_rounds : ∀ (n : ℕ) (x r : Fin n → F) (a b : ℕ → F), (∀ i, x i ≠ 1) →
    zerocheckRounds x (sum (2 ^ n) fun j => eqAt x j * (a j * b j)) (zerocheckMessages n x r a b) r =
      foldLow n r a 0 * foldLow n r b 0
  | 0, x, r, a, b, _ => by simp [zerocheckRounds, sum, eqAt_prod, foldLow]
  | n + 1, x, r, a, b, hx => by
    rw [zerocheckRounds_succ]
    change zerocheckRounds _ (zerocheckRound (x 0) _ (zerocheckMessage (2 ^ n) _ a b) (r 0))
      (zerocheckMessages n (fun i => x i.succ) (fun i => r i.succ) _ _) _ = _
    rw [zerocheck_step n x (hx 0), zerocheck_rounds n _ _ _ _ fun i => hx i.succ]
    simp only [foldLow]

omit [CharP F 2] in
theorem dot_fin (u : Fin 64 → F) (v : ℕ → F) : dot u v = ∑ s, u s * v s := by
  have finRange : ∀ (k : ℕ) (g : Fin k → F), (List.finRange k).foldr (fun s acc => g s + acc) 0 = ∑ i, g i := by
    intro k
    induction k with
    | zero => intro g; simp
    | succ k ih =>
      intro g
      rw [List.finRange_succ, List.foldr_cons, List.foldr_map, Fin.sum_univ_succ]
      exact congrArg _ (ih fun i => g i.succ)
  exact finRange 64 fun s => u s * v s.val

/-- **The skip domain's facts**, all the skip round reads of its four arguments at the coin z: `other` reads each
weight function `weights · s` at z from its values at the 64 nodes, and `vanishing` reads each product of two weight
functions, plus the one when they are the same, at z from its values at the nodes. Both hold when the weights are the
Lagrange weights of 64 skip points, the nodes are 64 other points, `other` is the nodes' Lagrange weights at z and
`vanishing` evaluates a polynomial of degree below 128 that vanishes on the skip points (`skipFacts_of_nodes`). -/
structure SkipFacts (weights : F → Fin 64 → F) (nodes : Fin 64 → F) (z : F) (vanishing other : Fin 64 → F) :
    Prop where
  other_reads : ∀ s, ∑ i, other i * weights (nodes i) s = weights z s
  vanishing_reads : ∀ s t, ∑ i, vanishing i * (weights (nodes i) s * weights (nodes i) t +
      if s = t then weights (nodes i) s else 0) = weights z s * weights z t + if s = t then weights z s else 0

/-- **The skip round**: where the constraints hold on the tables (az·bz = cz on the 64·2^n entries read) and the skip
domain's facts hold at z, the claim the skip round reads from the computation's rows is Σ_j eq(x, j)·a(j)·b(j) on
the extensions a, b at z. -/
theorem zerocheck_skip {n : ℕ} (weights : F → Fin 64 → F) (nodes : Fin 64 → F) (z : F) (vanishing other : Fin 64 → F)
    (facts : SkipFacts weights nodes z vanishing other) (x ρ : Fin n → F) (az bz cz : ℕ → F)
    (holds : ∀ i < 64 * 2 ^ n, az i * bz i = cz i) :
    skipRound (fun u v => ∑ i, u i * v i) vanishing other (zerocheckTables weights nodes x z ρ az bz cz).2.1.1
        (zerocheckTables weights nodes x z ρ az bz cz).2.1.2 =
      sum (2 ^ n) fun j => eqAt x j *
        ((dot (weights z) fun s => az (s + 64 * j)) * dot (weights z) fun s => bz (s + 64 * j)) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  let A : Fin 64 → Fin 64 → F := fun s t => ∑ j ∈ range (2 ^ n), eqAt x j * (az (s + 64 * j) * bz (t + 64 * j))
  have hP : ∀ y, (sum (2 ^ n) fun j => eqAt x j *
      ((dot (weights y) fun s => az (s + 64 * j)) * dot (weights y) fun s => bz (s + 64 * j))) =
        ∑ s, ∑ t, A s t * (weights y s * weights y t) := by
    intro y
    simp only [sum_eq, dot_fin, A, Finset.sum_mul, Finset.mul_sum]
    conv_rhs => rw [Finset.sum_comm]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => ?_
    ring
  have hC : ∀ y, (sum (2 ^ n) fun j => eqAt x j * dot (weights y) fun s => cz (s + 64 * j)) =
      ∑ s, A s s * weights y s := by
    intro y
    simp only [sum_eq, dot_fin, A, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j hj => ?_
    rw [holds (s + 64 * j) (by have := Finset.mem_range.mp hj; omega)]
    ring
  have hPC : ∀ y, (∑ s, ∑ t, A s t * (weights y s * weights y t)) + ∑ s, A s s * weights y s =
      ∑ s, ∑ t, A s t * (weights y s * weights y t + if s = t then weights y s else 0) := by
    intro y
    simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  simp only [skipRound, zerocheckTables]
  rw [hP z]
  simp only [hP, hC, hPC]
  have hv : (∑ i, vanishing i * ∑ s, ∑ t, A s t * (weights (nodes i) s * weights (nodes i) t +
      if s = t then weights (nodes i) s else 0)) =
        ∑ s, ∑ t, A s t * (weights z s * weights z t + if s = t then weights z s else 0) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [← facts.vanishing_reads s t, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have ho : (∑ i, other i * ∑ s, A s s * weights (nodes i) s) = ∑ s, A s s * weights z s := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [← facts.other_reads s, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [hv, ho, ← hPC]
  linear_combination (∑ s, A s s * weights z s) * two

/-- **The skip domain's facts hold** wherever the weights, the nodes and the two rows have the shape of
`Model.Arith.Correct.nodes`: 64 distinct skip points nS on which `lagS` interpolates every polynomial of degree below
64, the nodes nΛ on which `lagΛ` does, and `combW` reading on nΛ every polynomial of degree below 128 that vanishes on
nS. -/
theorem skipFacts_of_nodes (nS nΛ : Fin 64 → F) (hS : Function.Injective nS) (lagS lagΛ combW : F → Fin 64 → F)
    (hlagS : ∀ p : Polynomial F, p.natDegree < 64 → ∀ ζ, ∑ s, lagS ζ s * p.eval (nS s) = p.eval ζ)
    (hlagΛ : ∀ p : Polynomial F, p.natDegree < 64 → ∀ ζ, ∑ i, lagΛ ζ i * p.eval (nΛ i) = p.eval ζ)
    (hcomb : ∀ p : Polynomial F, p.natDegree < 128 → (∀ s, p.eval (nS s) = 0) →
      ∀ ζ, ∑ i, combW ζ i * p.eval (nΛ i) = p.eval ζ) (z : F) :
    SkipFacts lagS nΛ z (combW z) (lagΛ z) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have inj : Set.InjOn nS (Finset.univ : Finset (Fin 64)) := fun a _ b _ h => hS h
  let B : Fin 64 → Polynomial F := fun s => Lagrange.basis Finset.univ nS s
  have deg : ∀ s, (B s).natDegree ≤ 63 := fun s => by
    rw [Lagrange.natDegree_basis inj (Finset.mem_univ s)]; simp
  have at_node : ∀ s k, (B s).eval (nS k) = if k = s then 1 else 0 := fun s k => by
    by_cases h : k = s
    · subst h; rw [ite_eq_left_iff.mpr fun h => absurd rfl h]; exact Lagrange.eval_basis_self inj (Finset.mem_univ k)
    · rw [ite_eq_right_iff.mpr fun h' => absurd h' h]; exact Lagrange.eval_basis_of_ne (Ne.symm h) (Finset.mem_univ k)
  have hW : ∀ ζ s, lagS ζ s = (B s).eval ζ := fun ζ s => by
    rw [← hlagS (B s) (by have := deg s; omega) ζ]
    simp only [at_node, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  refine ⟨fun s => ?_, fun s t => ?_⟩
  · simp only [hW]
    exact hlagΛ (B s) (by have := deg s; omega) z
  · let p : Polynomial F := B s * B t + if s = t then B s else 0
    have hp : p.natDegree < 128 := by
      refine lt_of_le_of_lt (Polynomial.natDegree_add_le _ _) (max_lt ?_ ?_)
      · exact lt_of_le_of_lt (Polynomial.natDegree_mul_le) (by have := deg s; have := deg t; omega)
      · split_ifs
        · have := deg s; omega
        · simp
    have ev : ∀ y, p.eval y = lagS y s * lagS y t + if s = t then lagS y s else 0 := fun y => by
      simp only [p, hW, Polynomial.eval_add, Polynomial.eval_mul]
      split_ifs <;> simp
    have vanish : ∀ k, p.eval (nS k) = 0 := fun k => by
      rw [ev, hW, hW, at_node, at_node]
      by_cases hst : s = t
      · subst hst
        simp only [↓reduceIte]
        split_ifs
        · simp only [mul_one]; linear_combination two
        · simp only [mul_zero, add_zero]
      · simp only [hst, ↓reduceIte, add_zero]
        split_ifs with h1 h2 <;> first | (exact absurd (h1.symm.trans h2) hst) | simp
    have := hcomb p hp vanish z
    simp only [ev] at this
    exact this

omit [CharP F 2] in
/-- A coordinate y·(y + 1)⁻¹, as four of the deployed verifier's seven fixed coordinates are, is never 1. -/
theorem frac_ne_one (y : F) : y * (y + 1)⁻¹ ≠ 1 := by
  intro h
  by_cases hy : y + 1 = 0
  · rw [hy, inv_zero, mul_zero] at h; exact zero_ne_one h
  · have : y = y + 1 := by field_simp at h; exact h
    exact one_ne_zero (by linear_combination -this)

omit [CharP F 2] in
theorem outerPoint_ne_one {m : ℕ} (pinned : Fin 7 → F) (coins : Fin (m - 13) → F) (hp : ∀ i, pinned i ≠ 1)
    (hc : ∀ i, coins i ≠ 1) (i : Fin (m - 6)) : outerPoint pinned coins i ≠ 1 := by
  unfold outerPoint
  split_ifs
  · exact hp _
  · exact hc _

/-- **Completeness of the zerocheck.** Where the constraints hold on the tables (az·bz = cz on the 64·2^(m-6) entries
read), the skip domain's facts hold at z, and no coordinate of the outer point is 1, the check's equation holds on
the computation's own response: both sides are a·b at the coins, the computation's useful value. -/
theorem zerocheck_correct {m : ℕ} (pinned : Fin 7 → F) (vanishing other : Fin 64 → F) (coins : Fin (m - 13) → F)
    (weights : F → Fin 64 → F) (nodes : Fin 64 → F) (z : F) (ρ : Fin (m - 6) → F) (az bz cz : ℕ → F)
    (facts : SkipFacts weights nodes z vanishing other) (holds : ∀ i < 64 * 2 ^ (m - 6), az i * bz i = cz i)
    (one : ∀ i, outerPoint pinned coins i ≠ 1) :
    let out := zerocheckTables weights nodes (outerPoint pinned coins) z ρ az bz cz
    (zerocheckCheck (fun u v => ∑ i, u i * v i) (· * ·) pinned vanishing other coins out.2.1.1 out.2.1.2 z out.2.2.1
        ρ out.2.2.2.1 out.2.2.2.2).2 = (out.1.1 * out.1.2, out.1.1 * out.1.2) := by
  intro out
  simp only [zerocheckCheck]
  rw [zerocheck_skip weights nodes z vanishing other facts _ ρ az bz cz holds]
  exact Prod.ext (zerocheck_rounds _ _ _ _ _ one) rfl

end Constructions.FlockTyped
