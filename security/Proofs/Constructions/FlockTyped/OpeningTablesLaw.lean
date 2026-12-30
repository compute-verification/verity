import constructions.FlockTyped.OpeningTables
import Proofs.Constructions.FlockTyped.OpeningPieces

/-! **The opening's check from its tables is the check**: the basis at a point that ends in y's bits is its slice at y
(`basisAt_slice`), so the last word's weight from its parts is `residual` (`residualParts_at`), and `checkFromTables` and
`checkOpeningTables` are `checkFrom` and `checkOpening`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- The basis at a point whose last coordinates are the bits of y reads one slice of it. -/
theorem basisAt_slice (n ext : ℕ) (b : ℕ → F) (orig : List (Wide F)) (size : orig.length + ext = n) (y : ℕ) (hy : y < 2 ^ ext) :
    basisAt n b (orig ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0) =
      basisSlice b (eqTable orig.get) y := by
  rw [basisAt_eq _ _ _ (by simpa using size), foldList_append, foldList_bits _ _ _ hy, basisSlice, foldl_range, foldList_eq,
    foldLow_eq]
  refine Finset.sum_congr rfl fun u _ => ?_
  rw [← eqList_getD orig rfl, smul_ofE, entryMod_eqTable]
  rfl

theorem basisBits_eq (n ext : ℕ) (b : ℕ → F) (orig : List (Wide F)) (y : ℕ) :
    basisBits n ext b orig (eqTable orig.get) y =
      basisAt n b (orig ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide F) else 0) := by
  unfold basisBits
  split
  · next h => exact (basisAt_slice n ext b orig h.1 y h.2).symm
  · rfl

/-- **The last word's weight from its parts is `residual`.** -/
theorem residualParts_at (ω : ℕ → F) (n ext : ℕ) (b : ℕ → F) (initial : List (Wide F)) (levels : List (List (Wide F)))
    (samples : List (Sample F)) (cons : List (Consistency F)) :
    (residualParts ω n ext initial levels samples cons).at n ext b = residual ω n ext b initial levels samples cons := by
  funext y
  simp only [ResidualParts.at, residualParts, basisBits_eq, List.foldl_map]
  rfl

section check
variable {A : Type} [Sent F A] {Digest : Type} (ω : ℕ → F) (pack : Word → F) (low : F → ℕ)

theorem checkFromTables_eq (sch : List Level) (S : Constraints) (cap : List Digest) (b : Batched F A S)
    (r : OpeningResponse Digest A) (c : OpeningCoins F) (o : Openings Digest) (start : Carried F A) :
    checkFromTables ω pack low sch S cap b r c o start = checkFrom ω pack low sch S cap b r c o start := by
  simp only [checkFromTables, checkFrom, residualParts_at]

theorem checkOpeningTables_eq [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (saltBits : ℕ) (S : Constraints) (cap : List Digest) (b : Batched F A S) (r : OpeningResponse Digest A)
    (c : OpeningCoins F) (o : Openings Digest) :
    checkOpeningTables ω pack low node leaf saltBits S cap b r c o = checkOpening ω pack low node leaf saltBits S cap b r c o := by
  simp only [checkOpeningTables, checkOpening, checkFromTables_eq]

end check

end Constructions.FlockTyped
