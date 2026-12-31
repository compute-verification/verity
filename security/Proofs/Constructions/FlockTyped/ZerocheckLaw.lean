module

public import Proofs.Constructions.FlockTyped.LincheckPhase
public import constructions.FlockTyped.Zerocheck
public import Mathlib.Tactic.FieldSimp
public import Mathlib.LinearAlgebra.Lagrange

/-! The zerocheck's law, at a field of characteristic 2: its rounds move the claim Σ eq(x, j)·a(j)·b(j) to a·b at the
coins, wherever no coordinate of x is 1. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

theorem outerPoint_ne_one {m : ℕ} (pinned : Fin 7 → F) (coins : Fin (m - 13) → F) (hp : ∀ i, pinned i ≠ 1)
    (hc : ∀ i, coins i ≠ 1) (i : Fin (m - 6)) : outerPoint pinned coins i ≠ 1 := by
  unfold outerPoint
  split_ifs
  · exact hp _
  · exact hc _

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

/-- The zerocheck's claim about its tables with n rounds left at the coordinates x, Σ eq(x, j)·a(j)·b(j). -/
def zerocheckClaim (n : ℕ) (x : Fin n → F) (a b : ℕ → F) : F := sum (2 ^ n) fun j => eqAt x j * (a j * b j)

theorem zerocheckClaim_zero (x : Fin 0 → F) (a b : ℕ → F) : zerocheckClaim 0 x a b = a 0 * b 0 := by
  simp [zerocheckClaim, sum, eqAt_prod]

/-- The zerocheck's true claim after the coins l, with n rounds in all at the outer point x, on the tables a and b. -/
def zerocheckTruth (n : ℕ) (x : Fin n → F) (l : List F) (a b : ℕ → F) : F :=
  trueClaim (fun _ => halveLow) zerocheckClaim n x l a b

theorem zerocheckTruth_fold (n : ℕ) (x r : Fin n → F) (a b : ℕ → F) :
    zerocheckTruth n x (before r n) a b = foldLow n r a 0 * foldLow n r b 0 :=
  (trueClaim_before _ zerocheckClaim n x r a b).trans (zerocheckClaim_zero _ _ _)

variable [CharP F 2]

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

theorem zerocheck_moves :
    Moves (fun _ => halveLow) zerocheckMessageAt zerocheckRound (zerocheckClaim (F := F)) fun x => x ≠ 1 :=
  fun n x hx e a b => by
    rw [zerocheckMessageAt, entryMod_eqTable]
    exact zerocheck_step n x hx e a b

/-- **The zerocheck's rounds**: on the honest messages, wherever no coordinate is 1, the claim Σ eq(x, j)·a(j)·b(j)
ends at a·b, the tables folded at the coins. -/
theorem zerocheck_rounds (n : ℕ) (x r : Fin n → F) (a b : ℕ → F) (one : ∀ i, x i ≠ 1) :
    zerocheckRounds x (sum (2 ^ n) fun j => eqAt x j * (a j * b j)) (zerocheckMessages n x r a b) r =
      foldLow n r a 0 * foldLow n r b 0 :=
  (zerocheck_moves.rounds n x r a b one).trans (zerocheckClaim_zero _ _ _)

/-- **The skip round**: where the constraints hold on the tables (az·bz = cz on the 64·2^n entries read) and the skip
domain's facts hold at z, the claim the skip round reads from the computation's rows is Σ_j eq(x, j)·a(j)·b(j) on
the extensions a, b at z. -/
theorem zerocheck_skip {n : ℕ} (weights : F → Fin 64 → F) (nodes : Fin 64 → F) (z : F) (vanishing other : Fin 64 → F)
    (facts : SkipFacts weights nodes z vanishing other) (x ρ : Fin n → F) (az bz cz : ℕ → F)
    (holds : ∀ i < 64 * 2 ^ n, az i * bz i = cz i) :
    skipRound rowDot vanishing other (zerocheckTables weights nodes x z ρ az bz cz).2.1.1
        (zerocheckTables weights nodes x z ρ az bz cz).2.1.2 =
      sum (2 ^ n) fun j => eqAt x j *
        ((dot (weights z) fun s => az (s + 64 * j)) * dot (weights z) fun s => bz (s + 64 * j)) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  let A : Fin 64 → Fin 64 → F := fun s t => ∑ j ∈ range (2 ^ n), eqAt x j * (az (s + 64 * j) * bz (t + 64 * j))
  have hP : ∀ y, (sum (2 ^ n) fun j => eqAt x j *
      ((dot (weights y) fun s => az (s + 64 * j)) * dot (weights y) fun s => bz (s + 64 * j))) =
        ∑ s, ∑ t, A s t * (weights y s * weights y t) := fun y => sum_dot_mul _ _ _ az bz
  have hC : ∀ y, (sum (2 ^ n) fun j => eqAt x j * dot (weights y) fun s => cz (s + 64 * j)) =
      ∑ s, A s s * weights y s := fun y => (sum_dot _ _ _ cz).trans <| Finset.sum_congr rfl fun s _ =>
    congrArg (· * _) <| Finset.sum_congr rfl fun j hj => by
      rw [holds (s + 64 * j) (by have := Finset.mem_range.mp hj; omega)]
  have hPC : ∀ y, (∑ s, ∑ t, A s t * (weights y s * weights y t)) + ∑ s, A s s * weights y s =
      ∑ s, ∑ t, A s t * (weights y s * weights y t + if s = t then weights y s else 0) := by
    intro y
    simp only [mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  simp only [skipRound, rowDot_eq, zerocheckTables]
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

/-- **Completeness of the zerocheck.** Where the constraints hold on the tables (az·bz = cz on the 64·2^(m-6) entries
read), the skip domain's facts hold at z, and no coordinate of the outer point is 1, the check's product holds on the
computation's own response. -/
theorem zerocheck_correct (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (S : Constraints)
    (c : ZerocheckCoins F S) (az bz cz : ℕ → F)
    (facts : SkipFacts lagrange skip.nodes c.z (skip.vanishing c.z) (skip.other c.z))
    (holds : ∀ i < 64 * 2 ^ (S.m - 6), az i * bz i = cz i) (one : ∀ i, outerPoint pinned c.outer i ≠ 1) :
    let out := (zerocheckTables lagrange skip.nodes (outerPoint pinned c.outer) c.z c.ρ az bz cz).2
    (checkZerocheck skip pinned S ⟨out.1.1, out.1.2, out.2.1, out.2.2.1, out.2.2.2⟩ c).2.Holds := by
  intro out
  simp only [checkZerocheck, Product.Holds, out]
  rw [zerocheck_skip lagrange skip.nodes c.z _ _ facts _ c.ρ az bz cz holds]
  rw [zerocheckTables]
  exact zerocheck_rounds _ _ _ _ _ one

end Constructions.FlockTyped
