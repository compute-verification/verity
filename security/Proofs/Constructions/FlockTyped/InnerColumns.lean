module

public import Proofs.Constructions.FlockTyped.Counts.Strata
public import constructions.FlockTyped.Inner
public import Proofs.Constructions.FlockTyped.MerkleBinding

/-! The masked verifier samples columns with replacement after Y is fixed.
The openings can depend on the entire sample, including repeated positions. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Constructions.Common

/-- Exact probability of missing D, with independent draws and uniform
low bits. This includes repetitions and does not condition on distinctness. -/
theorem hits_columns_miss {E : Type} (elements : List E) (low : E → ℕ) (k n : ℕ)
    (D : Finset ℕ) (inside : D ⊆ Finset.range (2 ^ innerDepth k))
    (uniform : ∀ v < 2 ^ innerDepth k,
      hits elements (fun x => low x % 2 ^ innerDepth k = v) * 2 ^ innerDepth k = elements.length) :
    hits (seqs elements n) (fun xs => ∀ j ∈ columnsAt (k := k) low xs, j ∉ D) * (2 ^ innerDepth k) ^ n =
      (elements.length * (2 ^ innerDepth k - D.card)) ^ n := by
  have one := hits_slot elements low (innerDepth k) 0 D uniform
  simp only [Nat.zero_shiftLeft, Nat.zero_or, zero_mul, zero_add, Finset.filter_not,
    Finset.filter_mem_eq_inter, Finset.inter_eq_right.mpr inside, Finset.card_sdiff_of_subset inside,
    Finset.card_range] at one
  simp only [columnsAt, List.forall_mem_map]
  rw [hits_all_good, ← mul_pow, one]

variable {F Digest : Type} [Add F] [Mul F] [Zero F] [OfNat F 1] [DecidableEq F] [DecidableEq Digest]
  {S : Constraints} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (unpack : F → Word)
  (point : ℕ → F) (low : F → ℕ) (root : Digest) (rows : List (Equation (Affine F (padCount S))))
  (r : InnerResponse F Digest) (c : InnerCoins F)

/-- Every requested position has an authenticated answer satisfying the
polynomial equation. The two zips must refer to the same occurrence. -/
theorem checkInner_column (o : InnerOpenings F Digest) :
    let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r c o
    Hold test.1 → test.2 = true → ∀ j ∈ columnsAt (k := padCount S) low c.columns,
      ∃ u v salt path, (j, (u, v), salt, path) ∈
        (columnsAt (k := padCount S) low c.columns).zip (o.columns.zip (o.salts.zip o.paths)) ∧
        opens node leaf saltBits [root] 0 (innerDepth (padCount S)) 2 j
        [unpack u, unpack v] salt path = true ∧ codeAt r.y (point j) = u + c.β * v := by
  intro test eqs ok
  let js := columnsAt (k := padCount S) low c.columns
  simp only [test, checkInner, Bool.and_eq_true, beq_iff_eq, List.all_eq_true] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, queries⟩, cols⟩, salts⟩, paths⟩, _⟩, _⟩, _⟩, auth⟩ := ok
  have len : js.length = innerQueries := by simp [js, columnsAt, queries]
  intro j hj
  change j ∈ js at hj
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hj
  have pair := List.getElem_mem (l := js.zip o.columns) (n := i) (by simp [len, cols, len ▸ hi])
  have full := List.getElem_mem (l := js.zip (o.columns.zip (o.salts.zip o.paths))) (n := i)
    (by simp [len, cols, salts, paths, len ▸ hi])
  simp only [List.getElem_zip] at pair full
  refine ⟨_, _, _, _, full, auth _ full, ?_⟩
  exact eqs _ (List.mem_cons_of_mem _ (List.mem_map_of_mem pair))

/-- Compare the supplied paths to previously recorded openings. The
reference may be partial in practice. A failed reference check contributes
no collision and is excluded from the discrepancy count below. -/
def columnCollision (depth : ℕ) (saved : ℕ → (F × F) × List Bool × List Digest)
    (js : List ℕ) (o : InnerOpenings F Digest) :
    Option (HashCollision (fun x : List Word × List Bool => leaf x.1 x.2) ⊕
      HashCollision (fun x : Digest × Digest => node x.1 x.2)) :=
  (js.zip (o.columns.zip (o.salts.zip o.paths))).findSome? fun (j, (u, v), salt, path) =>
    let old := saved j
    let x := [unpack u, unpack v]
    let y := [unpack old.1.1, unpack old.1.2]
    if h : x ≠ y ∧ opens node leaf saltBits [root] 0 depth 2 j x salt path = true ∧
        opens node leaf saltBits [root] 0 depth 2 j y old.2.1 old.2.2 = true then
      some (pathCollision node leaf saltBits h.1 h.2.1 h.2.2)
    else none

/-- Fix Y and saved openings before sampling. Even allowing arbitrary
answers after the whole sample, passing without returning a collision
requires missing every disagreement with Y if queried disagreements
have saved paths. Unqueried positions may be filled arbitrarily. -/
theorem hits_checkInner (elements : List F) (inj : Function.Injective unpack)
    (saved : ℕ → (F × F) × List Bool × List Digest)
    (D : Finset ℕ) (inside : D ⊆ Finset.range (2 ^ innerDepth (padCount S)))
    (diff : ∀ j ∈ D, codeAt r.y (point j) ≠ (saved j).1.1 + c.β * (saved j).1.2)
    (uniform : ∀ v < 2 ^ innerDepth (padCount S),
      hits elements (fun x => low x % 2 ^ innerDepth (padCount S) = v) *
        2 ^ innerDepth (padCount S) = elements.length) :
    hits (seqs elements innerQueries) (fun xs => ∃ o : InnerOpenings F Digest,
      let test := checkInner (S := S) node leaf tauLeaf saltBits unpack point low root rows r
        { c with columns := xs } o
      Hold test.1 ∧ test.2 = true ∧
        (∀ j ∈ columnsAt (k := padCount S) low xs, j ∈ D →
          opens node leaf saltBits [root] 0 (innerDepth (padCount S)) 2 j
            [unpack (saved j).1.1, unpack (saved j).1.2] (saved j).2.1 (saved j).2.2 = true) ∧
        columnCollision node leaf saltBits unpack root (innerDepth (padCount S)) saved
          (columnsAt (k := padCount S) low xs) o = none) *
      (2 ^ innerDepth (padCount S)) ^ innerQueries ≤
      (elements.length * (2 ^ innerDepth (padCount S) - D.card)) ^ innerQueries := by
  refine (Nat.mul_le_mul_right _ (hits.mono _ ?_)).trans_eq
    (hits_columns_miss elements low (padCount S) innerQueries D inside uniform)
  rintro xs ⟨o, eqs, ok, valid, clean⟩ j hj bad
  obtain ⟨u, v, salt, path, mem, auth, eq⟩ := checkInner_column node leaf tauLeaf saltBits unpack
    point low root rows r { c with columns := xs } o eqs ok j hj
  have ne : [unpack u, unpack v] ≠ [unpack (saved j).1.1, unpack (saved j).1.2] := by
    intro same
    simp only [List.cons.injEq, and_true] at same
    exact diff j bad (by rw [eq, inj same.1, inj same.2])
  unfold columnCollision at clean
  have miss := List.findSome?_eq_none_iff.mp clean _ mem
  dsimp only at miss
  split at miss
  · contradiction
  · next no => exact no ⟨ne, auth, valid j hj bad⟩

end Constructions.FlockTyped
