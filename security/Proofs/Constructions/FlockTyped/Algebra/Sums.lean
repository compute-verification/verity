module

public import constructions.FlockTyped.Zerocheck
public import Proofs.Constructions.FlockTyped.Algebra.Lists

/-! The library's sums (`sum`, `dot`, `rowDot`, `extension`) as finite sums, and sums over a range by blocks. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-- Byte lookup selects precisely the weights of the set bits. -/
theorem byteSum_eq {R : Type} [AddCommMonoid R] (n : ℕ) (w : Vector R (n * 8))
    (bytes : Fin n → Fin 256) (bit : Fin (n * 8) → Bool)
    (read : ∀ (j : Fin n) (k : Fin 8), (bytes j).val.testBit k.val = bit ⟨8 * j.val + k.val, by omega⟩) :
    byteSum n (byteTables n w) bytes = ∑ i, if bit i then w[i] else 0 := by
  have entry (j : Fin n) : (byteTables n w)[256 * j.val + (bytes j).val] =
      ∑ k : Fin 8, if bit ⟨8 * j.val + k.val, by omega⟩ then w[8 * j.val + k.val] else 0 := by
    have hb := (bytes j).isLt
    simp only [byteTables, Vector.getElem_ofFn,
      show (256 * j.val + (bytes j).val) % 256 = (bytes j).val by omega,
      show (256 * j.val + (bytes j).val) / 256 = j.val by omega, read, Fin.foldl_eq_finRange_foldl]
    rw [finRange_foldl_ite, zero_add]
  simp only [byteSum, entry, Fin.foldl_eq_finRange_foldl]
  rw [finRange_foldl, zero_add, ← Fintype.sum_prod_type', ← Equiv.sum_comp (finProdFinEquiv (m := n) (n := 8))]
  refine Finset.sum_congr rfl fun x _ => ?_
  have idx : (finProdFinEquiv (m := n) (n := 8) x) = ⟨8 * x.1.val + x.2.val, by omega⟩ := Fin.ext (Nat.add_comm _ _)
  rw [idx]
  rfl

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

/-! ## Tables extended over the skip index -/

/-- A weighted sum of the products of two tables, each extended over the skip index at the weights u, by pairs of skip
indices. -/
theorem sum_dot_mul (N : ℕ) (e : ℕ → F) (u : Fin 64 → F) (a b : ℕ → F) :
    (sum N fun j => e j * ((dot u fun s => a (s + 64 * j)) * dot u fun s => b (s + 64 * j))) =
      ∑ s : Fin 64, ∑ t : Fin 64, (∑ j ∈ range N, e j * (a (s + 64 * j) * b (t + 64 * j))) * (u s * u t) := by
  simp only [sum_eq, dot_fin, Finset.sum_mul, Finset.mul_sum]
  conv_rhs => rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring

/-- A weighted sum of a table extended over the skip index at the weights u, by skip index. -/
theorem sum_dot (N : ℕ) (e : ℕ → F) (u : Fin 64 → F) (c : ℕ → F) :
    (sum N fun j => e j * dot u fun s => c (s + 64 * j)) =
      ∑ s : Fin 64, (∑ j ∈ range N, e j * c (s + 64 * j)) * u s := by
  simp only [sum_eq, dot_fin, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring

end Constructions.FlockTyped
