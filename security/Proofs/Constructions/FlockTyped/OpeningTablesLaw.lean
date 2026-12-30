import constructions.FlockTyped.OpeningTables
import Proofs.Constructions.FlockTyped.OpeningPieces

/-! **The opening's check from its tables is the check**, on sums that are the basis's (`SumsOf`): the last word's weight
from its parts is `residual` (`residualParts_at`), so `checkFromTables` and `checkOpeningTables` are `checkFrom` and
`checkOpening`. The basis at a point that ends in y's bits is its slice at y (`basisAt_slice`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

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

/-- Sums that are the basis's: at every point, `basisAt` at the point followed by y's bits. -/
def SumsOf (n ext : ℕ) (b : ℕ → F) (basis : BasisSums F) : Prop := ∀ point y, (basis point).fn y =
  basisAt n b (point ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0)

omit [CharP F 2] in
/-- **The last word's weight from its parts is `residual`.** -/
theorem residualParts_at (ω : ℕ → F) (n ext : ℕ) (b : ℕ → F) (basis : BasisSums F) (sums : SumsOf n ext b basis)
    (initial : List (Wide F)) (levels : List (List (Wide F))) (samples : List (Sample F)) (cons : List (Consistency F)) :
    (residualParts ω n ext initial levels samples cons).at (basis (residualParts ω n ext initial levels samples cons).orig) =
      residual ω n ext b initial levels samples cons := by
  funext y
  rw [ResidualParts.at, sums]
  simp only [residualParts, List.foldl_map]
  rfl

section check
variable {A : Type} [Sent F A] {Digest : Type} (ω : ℕ → F) (pack : Word → F) (low : F → ℕ)

omit [CharP F 2] in
theorem checkFromTables_eq (sch : List Level) (S : Constraints) (cap : List Digest) (b : Batched F A S) (basis : BasisSums F)
    (sums : SumsOf (S.m - 7) (lastCols S.m) (entryOr 0 b.basis) basis) (r : OpeningResponse Digest A) (c : OpeningCoins F)
    (o : Openings Digest) (start : Carried F A) :
    checkFromTables ω pack low sch S cap basis r c o start = checkFrom ω pack low sch S cap b r c o start := by
  simp only [checkFromTables, checkFrom, residualParts_at _ _ _ _ _ sums]
  rfl

omit [CharP F 2] in
theorem checkOpeningTables_eq [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (S : Constraints) (cap : List Digest) (b : Batched F A S) (basis : BasisSums F)
    (sums : SumsOf (S.m - 7) (lastCols S.m) (entryOr 0 b.basis) basis) (r : OpeningResponse Digest A) (c : OpeningCoins F)
    (o : Openings Digest) : checkOpeningTables ω pack low node leaf saltBits S cap b.total basis r c o =
      checkOpening ω pack low node leaf saltBits S cap b r c o := by
  simp only [checkOpeningTables, checkOpening, checkFromTables_eq _ _ _ _ _ _ b basis sums]

end check

end Constructions.FlockTyped
