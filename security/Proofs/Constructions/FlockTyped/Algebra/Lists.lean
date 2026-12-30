import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Ring

/-! Folds that add or multiply, as sums and products; lists zipped with their images and indices; and lists' first
entries. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

section add
variable {R α : Type} [AddCommMonoid R]

theorem foldl_sum (g : α → R) : ∀ (l : List α) (acc : R), l.foldl (fun acc j => acc + g j) acc = acc + (l.map g).sum
  | [], acc => by simp
  | j :: l, acc => by simp [foldl_sum g l, add_assoc]

theorem foldr_sum (g : α → R) (acc : R) : ∀ l : List α, l.foldr (fun j acc => g j + acc) acc = (l.map g).sum + acc
  | [] => by simp
  | j :: l => by simp [foldr_sum g acc l, add_assoc]

theorem foldl_sum_ite (b : α → Bool) (g : α → R) (l : List α) (acc : R) :
    l.foldl (fun acc j => if b j then acc + g j else acc) acc = acc + (l.map fun j => if b j then g j else 0).sum := by
  rw [← foldl_sum]
  congr 1
  funext acc j
  split <;> simp

theorem range_sum (f : ℕ → R) (N : ℕ) : ((List.range N).map f).sum = ∑ i ∈ range N, f i := rfl

theorem foldl_range (f : ℕ → R) (N : ℕ) : (List.range N).foldl (fun acc j => acc + f j) 0 = ∑ i ∈ range N, f i := by
  rw [foldl_sum, range_sum, zero_add]

theorem finRange_foldl {n : ℕ} (g : Fin n → R) (acc : R) :
    (List.finRange n).foldl (fun acc i => acc + g i) acc = acc + ∑ i, g i := by
  rw [foldl_sum, Fin.sum_univ_def]

theorem finRange_foldl_ite {n : ℕ} (b : Fin n → Bool) (g : Fin n → R) (acc : R) :
    (List.finRange n).foldl (fun acc i => if b i then acc + g i else acc) acc = acc + ∑ i, if b i then g i else 0 := by
  rw [foldl_sum_ite, Fin.sum_univ_def]

theorem foldr_finRange {n : ℕ} (g : Fin n → R) : (List.finRange n).foldr (fun i acc => g i + acc) 0 = ∑ i, g i := by
  rw [foldr_sum, add_zero, Fin.sum_univ_def]

end add

theorem foldl_mul_eq {R α : Type} [CommRing R] (g : α → R) : ∀ (l : List α) (acc : R),
    l.foldl (fun acc j => acc * g j) acc = acc * (l.map g).prod
  | [], acc => by simp
  | j :: l, acc => by simp [foldl_mul_eq g l, mul_assoc]

theorem zip_map_self {α β : Type} (f : α → β) : ∀ l : List α, (l.map f).zip l = l.map fun a => (f a, a)
  | [] => rfl
  | a :: l => by simp [zip_map_self f l]

theorem take_zipIdx {α : Type} (d : α) (row : List α) (L : ℕ) (hL : L ≤ row.length) :
    (row.take L).zipIdx = (List.range L).map fun l => (row.getD l d, l) := by
  apply List.ext_getElem (by simp; omega)
  intro i h₁ h₂
  simp at h₂
  simp [List.getElem_zipIdx, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show i < row.length by omega)]

/-- Two vectors agreeing below i list the same first i entries. -/
theorem take_ofFn_congr {α : Type} {n : Nat} (f g : Fin n → α) (i : Nat) (h : ∀ j : Fin n, j.val < i → f j = g j) :
    (List.ofFn f).take i = (List.ofFn g).take i := by
  apply List.ext_getElem (by simp)
  intro k h₁ h₂
  simp only [List.length_take, List.length_ofFn] at h₁
  simp only [List.getElem_take, List.getElem_ofFn]
  exact h ⟨k, by omega⟩ (show k < i by omega)

/-- A block's first i entries after a prefix: the prefix and the block's first i. -/
theorem take_block {α : Type} (A F T F' T' : List α) (i : Nat) (hi : i ≤ F.length) (hi' : i ≤ F'.length)
    (hF : F.take i = F'.take i) : (A ++ (F ++ T)).take (A.length + i) = (A ++ (F' ++ T')).take (A.length + i) := by
  rw [List.take_length_add_append, List.take_length_add_append, List.take_append_of_le_length hi,
    List.take_append_of_le_length hi', hF]

end Constructions.FlockTyped
