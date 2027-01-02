module

public import Proofs.Constructions.FlockTyped.Counts.Products
public import Proofs.Constructions.FlockTyped.Completeness
public import Proofs.Constructions.FlockTyped.OpeningSound

/-! Split the actual opening challenges just before the first sample of a fold. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F : Type} (elements : List F) (sch : List Level) (S : Constraints) (l : ℕ)

/-- All challenges of one nonfinal fold. -/
def foldChoices (i : ℕ) :=
  everyFold elements (sch.getD i noLevel) (sch.getD (i + 1) noLevel)

/-- The point, its batch, all preceding folds and the current lane challenges. -/
def beforeCap :=
  (seqs elements (S.m - 7)).flatMap fun p => elements.flatMap fun b =>
    (vectors ((List.range l).map (foldChoices elements sch))).flatMap fun fs =>
      (seqs (wides elements) (sch.getD l noLevel).lanes).map fun rs => (p, b, fs, rs)

/-- The current samples and queries, all subsequent folds and the final level. -/
def afterCap :=
  let next := sch.getD (l + 1) noLevel
  let samples := (seqs elements (next.cols + 4)).flatMap fun z => elements.map fun β => (z, β)
  (seqs samples 2).flatMap fun sm => (everyQuery elements (sch.getD l noLevel)).flatMap fun q =>
    (vectors (((List.range (sch.length - 1)).drop (l + 1)).map (foldChoices elements sch))).flatMap fun fs =>
      (seqs (wides elements) 4).flatMap fun rs =>
        (everyQuery elements (sch.getD (sch.length - 1) noLevel)).map fun last => (sm, q, fs, rs, last)

def joinAtCap (x : List F × F × List (FoldCoins F) × List (Wide F))
    (y : List (List F × F) × QueryCoins F × List (FoldCoins F) × List (Wide F) × QueryCoins F) :
    OpeningCoins F :=
  let (point, batch, earlier, lanes) := x
  let (samples, query, later, rounds, last) := y
  ⟨point, batch, earlier ++ ⟨lanes, samples, query⟩ :: later, rounds, last⟩

/-- Exact enumeration, preserving multiplicities and order. -/
theorem opening_at_cap (valid : l < sch.length - 1) :
    everyOpening elements sch S =
      (beforeCap elements sch S l).flatMap fun x => (afterCap elements sch l).map (joinAtCap x) := by
  have cut : List.range (sch.length - 1) =
      List.range l ++ l :: (List.range (sch.length - 1)).drop (l + 1) := by
    have h := List.take_append_drop (l + 1) (List.range (sch.length - 1))
    rw [List.take_range, Nat.min_eq_left valid, List.range_succ, List.append_assoc, List.singleton_append] at h
    exact h.symm
  unfold everyOpening
  rw [cut, List.map_append, List.map_cons, vectors_append, vectors]
  simp only [beforeCap, afterCap, everyFold, List.flatMap_assoc, List.map_flatMap,
    List.flatMap_map, List.map_map, Function.comp_def, joinAtCap]
  rfl

/-- Read the challenges already drawn when the cap is sent. -/
def openingPrefix [OfNat F 0] (c : OpeningCoins F) :=
  (c.point, c.batch, c.folds.take l, (foldCoinsAt c l).rounds)

/-- The challenges available when sending the cap in fold l.
Neither sample of this fold has yet been drawn. -/
def sameCapPrefix [OfNat F 0] (a b : HiddenCoins F) : Prop :=
  a.opening.point = b.opening.point ∧ a.opening.batch = b.opening.batch ∧ a.pair = b.pair ∧
  a.opening.folds.take l = b.opening.folds.take l ∧
  (foldCoinsAt a.opening l).rounds = (foldCoinsAt b.opening l).rounds

/-- The prefix is recoverable from the actual challenges. It cannot
encode any extra information about the continuation. -/
theorem joined_cap_prefix [OfNat F 0]
    (x : List F × F × List (FoldCoins F) × List (Wide F)) (hx : x ∈ beforeCap elements sch S l)
    (y : List (List F × F) × QueryCoins F × List (FoldCoins F) × List (Wide F) × QueryCoins F) :
    openingPrefix l (joinAtCap x y) = x := by
  simp only [beforeCap, List.mem_flatMap, List.mem_map] at hx
  obtain ⟨p, _, b, _, fs, hfs, rs, _, rfl⟩ := hx
  have len : fs.length = l := by simpa using length_of_mem_vectors hfs
  simp only [openingPrefix, joinAtCap, foldCoinsAt, ← len, List.take_left,
    List.getD_eq_getElem?_getD, List.getElem?_append, lt_self_iff_false, ↓reduceIte,
    Nat.sub_self, List.getElem?_cons_zero, Option.getD_some]

end Constructions.FlockTyped
