module

public import Proofs.Constructions.FlockTyped.Counts.Vanishing

/-! How many draws a multilinear form of two blocks of a draw's coordinates vanishes at, the coordinates between them
unread. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity

variable {F : Type} [Field F]

/-- **A form of two blocks of a draw's coordinates.** The sum Σ_o Σ_i eq(r₀…, i)·eq(r_s…, o)·d(i, o), over the first a
    coordinates and the b from s on, with d nonzero somewhere, vanishes on at most n·|elements|^(n−1) of the draws of
    n = s + b coordinates. -/
theorem hits_eqAt_apart (elements : List F) (nodup : elements.Nodup) {a s b n : ℕ} (ha : a ≤ s) (hn : s + b = n)
    (d : Fin (2 ^ a) → Fin (2 ^ b) → F) (i₀ : Fin (2 ^ a)) (o₀ : Fin (2 ^ b)) (nz : d i₀ o₀ ≠ 0) :
    hits (draws elements n) (fun r => ∑ o : Fin (2 ^ b), ∑ i : Fin (2 ^ a),
      eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) i.val * eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) o.val *
        d i o = 0) ≤ n * elements.length ^ (n - 1) := by
  classical
  have hM : 2 ^ a ≤ 2 ^ s := Nat.pow_le_pow_right (by norm_num) ha
  let φ : Fin (2 ^ a) × Fin (2 ^ b) → ℕ := fun x => x.1.val + 2 ^ s * x.2.val
  have mod : ∀ x, φ x % 2 ^ s = x.1.val := fun x => by
    simp only [φ]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (lt_of_lt_of_le x.1.isLt hM)]
  have div : ∀ x, φ x / 2 ^ s = x.2.val := fun x => by
    simp only [φ]
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos s), Nat.div_eq_of_lt (lt_of_lt_of_le x.1.isLt hM), zero_add]
  have lt : ∀ x, φ x < 2 ^ n := fun x => by
    have h1 : x.1.val + 2 ^ s * x.2.val < 2 ^ s * (x.2.val + 1) := by
      have := lt_of_lt_of_le x.1.isLt hM; rw [Nat.mul_succ]; omega
    have h2 : 2 ^ s * (x.2.val + 1) ≤ 2 ^ s * 2 ^ b := Nat.mul_le_mul_left _ x.2.isLt
    rw [← hn, pow_add]; exact lt_of_lt_of_le h1 h2
  let D : ℕ → F := fun u => if h : u % 2 ^ s < 2 ^ a ∧ u / 2 ^ s < 2 ^ b then d ⟨_, h.1⟩ ⟨_, h.2⟩ else 0
  have Dφ : ∀ x, D (φ x) = d x.1 x.2 := fun x => by
    have h : φ x % 2 ^ s < 2 ^ a ∧ φ x / 2 ^ s < 2 ^ b := by rw [mod, div]; exact ⟨x.1.isLt, x.2.isLt⟩
    simp only [D, dite_eq_left h]
    congr 1 <;> exact Fin.ext (by simp [mod, div])
  have off : ∀ (r : Fin n → F), ∀ u ∈ range (2 ^ n), u ∉ univ.image φ → eqAt r u * D u = 0 := by
    intro r u _ hu
    simp only [D]
    split
    · next h =>
      exact absurd (mem_image.mpr ⟨(⟨_, h.1⟩, ⟨_, h.2⟩), mem_univ _, by simp only [φ]; exact Nat.mod_add_div u _⟩) hu
    · exact mul_zero _
  refine (hits.mono _ fun r hr => ?_).trans
    (hits_eqAt elements nodup n D (φ (i₀, o₀)) (lt _) (by rw [Dφ]; exact nz))
  have sub : univ.image φ ⊆ range (2 ^ n) := fun u hu => by
    obtain ⟨x, _, rfl⟩ := mem_image.mp hu; exact mem_range.mpr (lt x)
  have inj : Set.InjOn φ ↑(univ : Finset (Fin (2 ^ a) × Fin (2 ^ b))) := fun x _ y _ h =>
    Prod.ext (Fin.ext (by rw [← mod x, ← mod y, h])) (Fin.ext (by rw [← div x, ← div y, h]))
  have split : ∀ x, eqAt r (φ x) = eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) x.1.val *
      eqAt (fun j : Fin (s - a) => r ⟨a + j.val, by omega⟩) 0 *
        eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) x.2.val := fun x => by
    rw [eqAt_add hn.symm r (lt_of_lt_of_le x.1.isLt hM),
      ← Nat.add_zero x.1.val, ← Nat.mul_zero (2 ^ a), eqAt_add (Nat.add_sub_cancel' ha).symm _ x.1.isLt 0]
    simp only [Nat.mul_zero, Nat.add_zero]
  rw [← sum_subset sub (off r), sum_image inj, ← univ_product_univ, sum_product, sum_comm]
  simp only [split, Dφ]
  calc _ = eqAt (fun j : Fin (s - a) => r ⟨a + j.val, by omega⟩) 0 * ∑ o : Fin (2 ^ b), ∑ i : Fin (2 ^ a),
        eqAt (fun j : Fin a => r ⟨j.val, by omega⟩) i.val * eqAt (fun j : Fin b => r ⟨s + j.val, by omega⟩) o.val *
          d i o := by
        rw [mul_sum]; refine sum_congr rfl fun o _ => ?_; rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    _ = 0 := by rw [hr, mul_zero]

end Constructions.FlockTyped
