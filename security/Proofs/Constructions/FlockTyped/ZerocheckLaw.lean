import Proofs.Constructions.FlockTyped.LincheckLaw
import constructions.FlockTyped.Zerocheck
import Mathlib.Tactic.FieldSimp

/-! The zerocheck's law, at a field of characteristic 2: its rounds move the claim Σ eq(x, j)·a(j)·b(j) to a·b at the
coins, wherever no coordinate of x is 1. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2]

/-- One round at a coordinate other than 1 moves the claim about 2·2^n entries to the claim about the halves. -/
theorem zerocheck_step (n : ℕ) (x : Fin (n + 1) → F) (hx : x 0 ≠ 1) (r : F) (a b : ℕ → F) :
    zerocheckRound (x 0) (sum (2 ^ (n + 1)) fun j => eqTable (n + 1) x j * (a j * b j))
        (zerocheckMessage (2 ^ n) (eqTable n fun i => x i.succ) a b) r =
      sum (2 ^ n) fun j => eqTable n (fun i => x i.succ) j * (halve (2 ^ n) r a j * halve (2 ^ n) r b j) := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have unit : (1 + x 0) ≠ 0 := fun h => hx (by linear_combination h - two)
  set e := eqTable n fun i => x i.succ
  have claim : (sum (2 ^ (n + 1)) fun j => eqTable (n + 1) x j * (a j * b j)) =
      (1 + x 0) * (sum (2 ^ n) fun j => e j * (a j * b j)) +
        x 0 * sum (2 ^ n) fun j => e j * (a (j + 2 ^ n) * b (j + 2 ^ n)) := by
    simp only [sum_eq, pow_succ, mul_two, Finset.sum_range_add, Finset.mul_sum]
    congr 1
    · refine Finset.sum_congr rfl fun j hj => ?_
      simp only [eqTable, Finset.mem_range.mp hj, ↓reduceIte, e]
      ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      simp only [eqTable, show ¬ 2 ^ n + j < 2 ^ n by omega, ↓reduceIte, Nat.add_sub_cancel_left, e]
      rw [Nat.add_comm (2 ^ n) j]
      ring
  have zero : ∀ s₀ s₁ : F, ((1 + x 0) * s₀ + x 0 * s₁ + s₁ * x 0) * (1 + x 0)⁻¹ = s₀ := by
    intro s₀ s₁
    field_simp
    linear_combination (x 0 * s₁) * two
  simp only [zerocheckRound, zerocheckMessage, claim, zero]
  simp only [sum_eq, halve, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  linear_combination (e j * r * (a (j + 2 ^ n) * b (j + 2 ^ n))) * two

/-- **The zerocheck's rounds**: on the honest messages, wherever no coordinate is 1, the claim Σ eq(x, j)·a(j)·b(j)
ends at a·b, the tables folded at the coins. -/
theorem zerocheck_rounds : ∀ (n : ℕ) (x r : Fin n → F) (a b : ℕ → F), (∀ i, x i ≠ 1) →
    zerocheckRounds x (sum (2 ^ n) fun j => eqTable n x j * (a j * b j)) (zerocheckMessages n x r a b) r =
      fold 1 n r a 0 * fold 1 n r b 0
  | 0, x, r, a, b, _ => by simp [zerocheckRounds, sum, eqTable, fold]
  | n + 1, x, r, a, b, hx => by
    rw [zerocheckRounds_succ]
    change zerocheckRounds _ (zerocheckRound (x 0) _ (zerocheckMessage (2 ^ n) _ a b) (r 0))
      (zerocheckMessages n (fun i => x i.succ) (fun i => r i.succ) _ _) _ = _
    rw [zerocheck_step n x (hx 0), zerocheck_rounds n _ _ _ _ fun i => hx i.succ]
    simp only [fold, Nat.one_mul]

/-- **Completeness of the zerocheck.** Wherever no coordinate of the outer point is 1, and the skip round reads its
rows as the claim Σ eq(x, j)·a(j)·b(j) on the extensions at z (which holds when az·bz = cz on the trace and the
weights are the skip domain's), the check's equation holds on the computation's own response: both sides are a·b at
the coins, the computation's useful value. -/
theorem zerocheck_correct {m : ℕ} (dot' : (Fin 64 → F) → (Fin 64 → F) → F) (pinned : Fin 7 → F)
    (vanishing other : Fin 64 → F) (coins : Fin (m - 13) → F) (weights : F → Fin 64 → F) (nodes : Fin 64 → F)
    (z : F) (ρ : Fin (m - 6) → F) (az bz cz : ℕ → F) (one : ∀ i, outerPoint pinned coins i ≠ 1)
    (skip : skipRound dot' vanishing other
        (zerocheckTables weights nodes (outerPoint pinned coins) z ρ az bz cz).2.1.1
        (zerocheckTables weights nodes (outerPoint pinned coins) z ρ az bz cz).2.1.2 =
      sum (2 ^ (m - 6)) fun j => eqTable (m - 6) (outerPoint pinned coins) j *
        ((dot (weights z) fun s => az (s + 64 * j)) * dot (weights z) fun s => bz (s + 64 * j))) :
    let out := zerocheckTables weights nodes (outerPoint pinned coins) z ρ az bz cz
    (zerocheckCheck dot' (· * ·) pinned vanishing other coins out.2.1.1 out.2.1.2 z out.2.2.1 ρ
        out.2.2.2.1 out.2.2.2.2).2 = (out.1.1 * out.1.2, out.1.1 * out.1.2) := by
  intro out
  simp only [zerocheckCheck]
  rw [skip]
  exact Prod.ext (zerocheck_rounds _ _ _ _ _ one) rfl

end Constructions.FlockTyped
