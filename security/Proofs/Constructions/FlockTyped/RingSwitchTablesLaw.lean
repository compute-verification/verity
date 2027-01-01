module

public import constructions.FlockTyped.RingSwitchTables
public import Proofs.Constructions.FlockTyped.OpeningPieces
public import Proofs.Constructions.FlockTyped.RingSwitchPhase

/-! **The ring switch's basis, summed without being built** (`switchedBasis_eq`). An element is the sum of its bits'
elements, so bit i of e·x is Σ_j (bit j of e)·(bit i of X_j·x) (`coordinate_mul`): the 128 sums at one more coordinate, and the
slice at y, are read from the 128 before (`columnSum_get`, `basisSum_eq`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- The slice of the basis b at y, summed at the weights of the coordinates below it. -/
def basisSlice {len : ℕ} (b : ℕ → F) (weights : Vector (Wide F) (2 ^ len)) (y : ℕ) : Wide F :=
  (List.range (2 ^ len)).foldl (fun acc u => acc + entryMod weights u * b (u + 2 ^ len * y)) 0

/-- The basis at a point whose last coordinates are the bits of y reads one slice of it. -/
theorem basisAt_slice (n ext : ℕ) (b : ℕ → F) (orig : List (Wide F)) (size : orig.length + ext = n) (y : ℕ) (hy : y < 2 ^ ext) :
    basisAt n b (orig ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0) =
      basisSlice b (eqTable orig.get) y := by
  rw [basisAt_eq _ _ _ (by simpa using size), foldList_append, foldList_bits _ _ _ hy, basisSlice, foldl_range, foldList_eq,
    foldLow_eq]
  refine Finset.sum_congr rfl fun u _ => ?_
  rw [← eqList_getD orig rfl, smul_ofE, entryMod_eqTable]
  rfl

variable (p : Packing F) (facts : PackingFacts p)
include facts

omit [Extension F] in
theorem coordinate_mul (e x : F) (i : Fin 128) :
    p.coordinate i (e * x) = ∑ j, p.coordinate j e * p.coordinate i (p.basis j * x) := by
  conv_lhs => rw [← facts.pack_bit e, pack_eq, Finset.sum_mul, coordinate_sum p facts]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Packing.coordinate, Packing.coordinate]
  cases p.bit e j
  · simp [Packing.coordinate, bit_zero p facts]
  · simp [Packing.coordinate]

omit [Extension F] in
theorem coordinate_add (a b : F) (i : Fin 128) : p.coordinate i (a + b) = p.coordinate i a + p.coordinate i b :=
  map_add (coordinateHom p facts i) a b

omit facts in
theorem columnStep_get (r : Wide F) (x : F) (a : Vector (Wide F) 128) (i : Fin 128) :
    (columnStep p r x a)[i] = a[i] * ((1 : Wide F) + r) + ∑ j, a[j] * Wide.ofE (p.coordinate i (p.basis j * x)) := by
  simp only [columnStep_eq, Fin.getElem_fin, Vector.getElem_ofFn, Fin.foldl_eq_finRange_foldl]
  refine (finRange_foldl_ite (fun j : Fin 128 => p.bit (p.basis j * x) i) (fun j => a[j]) (a[i] * ((1 : Wide F) + r))).trans ?_
  have entry : ∀ j : Fin 128, (if p.bit (p.basis j * x) i then a[j] else 0) = a[j] * Wide.ofE (p.coordinate i (p.basis j * x)) := by
    intro j
    unfold Packing.coordinate
    cases p.bit (p.basis j * x) i
    · ext <;> simp
    · ext <;> simp
  rw [Finset.sum_congr rfl fun j _ => entry j]
  rfl

/-- Column i is the sum it stands for. -/
theorem columnSum_get (x : ℕ → F) (i : Fin 128) : ∀ (point : List (Wide F)) (at_ : ℕ), (columnSum p x point at_)[i] =
    ∑ u ∈ range (2 ^ point.length),
      eqList point u * Wide.ofE (p.coordinate i (eqAt (fun j : Fin point.length => x (at_ + j.val)) u)) := by
  intro point
  induction point generalizing i with
  | nil =>
    intro at_
    simp only [columnSum, Fin.getElem_fin, Vector.getElem_ofFn, List.length_nil, pow_zero, Finset.sum_range_one, eqList,
      eqAt_none rfl, one_mul, Packing.coordinate]
    cases p.bit 1 i <;> rfl
  | cons r point ih =>
    intro at_
    rw [columnSum, columnStep_get p, ih]
    simp only [ih]
    have low : ∀ u, eqList (r :: point) (2 * u) = (1 + r) * eqList point u ∧ eqList (r :: point) (2 * u + 1) = r * eqList point u :=
      fun u => eqAt_low (n := point.length) (r :: point).get u
    have claim : ∀ u, eqAt (fun j : Fin (point.length + 1) => x (at_ + j.val)) (2 * u) =
        (1 + x at_) * eqAt (fun j : Fin point.length => x (at_ + 1 + j.val)) u ∧
          eqAt (fun j : Fin (point.length + 1) => x (at_ + j.val)) (2 * u + 1) =
            x at_ * eqAt (fun j : Fin point.length => x (at_ + 1 + j.val)) u := fun u => by
      have h := eqAt_low (n := point.length) (fun j : Fin (point.length + 1) => x (at_ + j.val)) u
      have shift : (fun k : Fin point.length => x (at_ + k.succ.val)) = fun j : Fin point.length => x (at_ + 1 + j.val) := by
        funext k; congr 1; rw [Fin.val_succ]; omega
      simp only [shift] at h
      exact h
    rw [List.length_cons, pow_succ, Nat.mul_comm _ 2, sum_pairs]
    simp only [low, claim]
    rw [Finset.sum_mul]
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun u _ => ?_
    generalize eqAt (fun j : Fin point.length => x (at_ + 1 + j.val)) u = e
    have moved : ∑ j, eqList point u * Wide.ofE (p.coordinate j e) * Wide.ofE (p.coordinate i (p.basis j * x at_)) =
        eqList point u * Wide.ofE (p.coordinate i (x at_ * e)) := by
      rw [mul_comm (x at_) e, coordinate_mul p facts e (x at_) i, ofE_sum, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by rw [ofE_mul, mul_assoc]
    rw [moved, add_mul 1 (x at_) e, one_mul, coordinate_add p facts, ofE_add]
    linear_combination (-(r * eqList point u * Wide.ofE (p.coordinate i (x at_ * e)))) * (wide_two (F := F))

/-- One claim's slice, from its columns. -/
theorem slice_eq (x : ℕ → F) (w : Vector F 128) (point : List (Wide F)) (ext y : ℕ) :
    ∑ j : Fin 128, (columnSum p x point 0)[j] *
        p.weigh (byteTables 16 w) (p.basis j * eqAt (fun j : Fin ext => x (point.length + j.val)) y) =
      ∑ u ∈ range (2 ^ point.length), eqList point u * Wide.ofE (∑ i : Fin 128, w[i] * p.coordinate i
        (eqAt (fun j : Fin (point.length + ext) => x j.val) (u + 2 ^ point.length * y))) := by
  simp only [columnSum_get p facts, smul_ofE, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun u hu => ?_
  rw [eqAt_add rfl (fun j : Fin (point.length + ext) => x j.val) (Finset.mem_range.mp hu) y]
  simp only [Nat.zero_add]
  generalize eqAt (fun j : Fin point.length => x j.val) u = e
  generalize eqAt (fun j : Fin ext => x (point.length + j.val)) y = h
  simp only [weigh_eq, mul_assoc, ← Finset.mul_sum]
  congr 1
  simp only [← ofE_mul, ← ofE_sum]
  congr 1
  simp only [coordinate_mul p facts e h, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

/-- **The ring switch's basis's sums, without the basis**, are the basis's. -/
theorem switchedBasis_eq {A : Type} (S : Constraints) (cs : Fin S.claims → Claim F A S) (c : RingSwitchCoins F S)
    (n ext : ℕ) : switchedBasis p S cs c n ext = sumsOf n ext (entryOr 0 (switchBasis p S cs c)) := by
  funext point
  simp only [switchedBasis, Switch.sumColumns_eq, memo_eq, sumsOf]
  congr 1
  funext y
  split
  swap
  · rfl
  · next h =>
    obtain ⟨len, hn, hy⟩ := h
    rw [ite_eq_left ⟨len, hn⟩]
    refine Eq.trans ?_ (basisAt_slice n ext (entryOr 0 (switchBasis p S cs c)) point len y hy).symm
    subst hn
    simp only [basisSlice, entryMod_eqTable]
    rw [foldl_range]
    have entry : ∀ u ∈ range (2 ^ point.length), entryOr 0 (switchBasis p S cs c) (u + 2 ^ point.length * y) =
        ∑ k, (∑ i : Fin 128, eqAt (c.points k) i.val * p.coordinate i (eqAt (cs k).tail (u + 2 ^ point.length * y))) * c.batch k := by
      intro u hu
      have hv : u + 2 ^ point.length * y < 2 ^ (S.m - 7) := by
        rw [← len, pow_add]
        calc u + 2 ^ point.length * y < 2 ^ point.length + 2 ^ point.length * y := Nat.add_lt_add_right (Finset.mem_range.mp hu) _
          _ = 2 ^ point.length * (y + 1) := by ring
          _ ≤ _ := Nat.mul_le_mul_left _ hy
      rw [entryOr, dite_eq_left hv, switchBasis_get _ _ _ _ _ hv]
    refine Eq.trans ?_ (Finset.sum_congr rfl fun u hu => by rw [entry u hu]).symm
    simp only [basisSum, switchedClaims, List.map_map, List.foldl_map, Function.comp]
    rw [finRange_foldl (fun k : Fin S.claims => _), zero_add]
    simp only [smul_ofE, ofE_sum, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    let x := entryOr 0 (Vector.ofFn (cs k).tail)
    have tail : ∀ v, eqAt (fun j : Fin (point.length + ext) => x j.val) v = eqAt (cs k).tail v := by
      have go : ∀ m, m = S.m - 7 → ∀ v, eqAt (fun j : Fin m => x j.val) v = eqAt (cs k).tail v := by
        rintro _ rfl v
        congr 1
        funext j
        simp [x, entryOr]
      exact go _ len
    have slice := slice_eq p facts x (eqTable (c.points k)) point ext y
    simp only [tail, smul_ofE] at slice
    rw [Fin.foldl_eq_finRange_foldl, finRange_foldl, zero_add]
    refine (congrArg (· * Wide.ofE (c.batch k)) slice).trans ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun u _ => ?_
    rw [ofE_mul, mul_assoc]
    exact congrArg (fun v => eqList point u * (Wide.ofE v * Wide.ofE (c.batch k)))
      (Finset.sum_congr rfl fun i _ => congrArg (· * _) (eqTable_get (c.points k) i.val i.isLt))

end Constructions.FlockTyped
