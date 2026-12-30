import constructions.FlockTyped.Zerocheck
import Proofs.Constructions.FlockTyped.Algebra.Lists

/-! The library's sums (`sum`, `dot`, `rowDot`, `extension`) as finite sums, and sums over a range by blocks. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-! ## Sums over ranges -/

section range
variable {R : Type} [AddCommMonoid R]

theorem sum_range_mul (f : ℕ → R) (b : ℕ) : ∀ a, ∑ k ∈ range (a * b), f k = ∑ i ∈ range a, ∑ j ∈ range b, f (i * b + j)
  | 0 => by simp
  | a + 1 => by rw [Nat.succ_mul, Finset.sum_range_add, sum_range_mul f b a, Finset.sum_range_succ]

theorem sum_pairs (N : ℕ) (f : ℕ → R) : ∑ j ∈ range (2 * N), f j = ∑ i ∈ range N, (f (2 * i) + f (2 * i + 1)) := by
  rw [Nat.mul_comm, sum_range_mul]
  exact Finset.sum_congr rfl fun i _ => by rw [sum_range_succ, sum_range_one, Nat.mul_comm, Nat.add_zero]

theorem swap3 {α β γ : Type} {s₁ : Finset α} {s₂ : Finset β} {s₃ : Finset γ} (f : α → β → γ → R) :
    ∑ c ∈ s₁, ∑ i ∈ s₂, ∑ o ∈ s₃, f c i o = ∑ o ∈ s₃, ∑ i ∈ s₂, ∑ c ∈ s₁, f c i o := by
  rw [Finset.sum_comm]
  exact (Finset.sum_congr rfl fun i _ => Finset.sum_comm).trans Finset.sum_comm

end range

/-! ## The library's sums -/

variable {F : Type} [Field F]

theorem sum_eq (h : ℕ) (f : ℕ → F) : sum h f = ∑ i ∈ range h, f i := by
  rw [sum, foldr_sum, add_zero, range_sum]

theorem dot_fin (u : Fin 64 → F) (v : ℕ → F) : dot u v = ∑ s, u s * v s := foldr_finRange fun s => u s * v s.val

theorem dot_eq (v w : ℕ → F) : dot (fun s : Fin 64 => w s.val) v = sum 64 fun s => v s * w s := by
  rw [dot_fin, sum_eq, ← Fin.sum_univ_eq_sum_range]
  exact Finset.sum_congr rfl fun s _ => mul_comm _ _

theorem rowDot_eq (u v : Fin 64 → F) : rowDot u v = ∑ i, u i * v i := by
  rw [rowDot, dot_fin]
  exact Finset.sum_congr rfl fun s _ => by simp [s.isLt, mul_comm]

theorem extension_sum {m : ℕ} (w : Fin 64 → F) (p : Fin (m - 6) → F) (x : ℕ → Bool) :
    extension (m := m) w p x =
      ∑ a ∈ range (2 ^ m), if x a then w ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt p (a / 64) else 0 := by
  rw [extension, foldl_sum_ite, zero_add, range_sum]

end Constructions.FlockTyped
