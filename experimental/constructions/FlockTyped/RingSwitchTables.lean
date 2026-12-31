module

public import constructions.FlockTyped.Session

/-! The ring switch's basis, read by its sums alone. The opening reads the basis at a point of K whose last coordinates
are the bits of an entry y: Σ_u eq(point, u)·basis(u + 2^k·y). Claim by claim the basis at an index is a sum over bits i of
bit i of eq(x, ·), which is additive in eq and not a product in x, so the sum over u does not split into the coordinates.
Its 128 parts do (`columnSum`): Σ_u eq(point, u)·(bit i of eq(x, u)) moves by one coordinate at a time, in 128 columns, and y's
part comes last (`basisSum`). Nothing of the basis's size is built. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- One coordinate more, r of the point and x of the claim's: column i becomes (1 + r)·a(i) plus the columns j whose
    element times x has bit i. -/
def columnStep [Extension E] (p : Packing E) (r : Wide E) (x : E) (a : Vector (Wide E) 128) : Vector (Wide E) 128 :=
  let moved := Vector.ofFn fun j => p.basis j * x
  let stay : Wide E := (1 : Wide E) + r
  Vector.ofFn fun i => Fin.foldl 128 (fun acc j => if p.bit moved[j] i then acc + a[j] else acc) (a[i] * stay)

/-- Σ_u eq(point, u)·(bit i of eq(x, u)), for the 128 bits i, x read from coordinate `at_` on. -/
def columnSum [Extension E] (p : Packing E) (x : Nat → E) : List (Wide E) → Nat → Vector (Wide E) 128
  | [], _ => Vector.ofFn fun i => if p.bit 1 i then 1 else 0
  | r :: point, at_ => columnStep p r (x at_) (columnSum p x point (at_ + 1))

/-- A claim as the basis reads it: its point's tail, the byte tables of its seven coins, and its batching coin. -/
structure SwitchedClaim (E : Type) where (tail : Nat → E) (tables : Vector E (16 * 256)) (batch : E)

/-- Every claim's, for the basis. -/
def switchedClaims {A : Type} (S : Constraints) (cs : Fin S.claims → Claim E A S) (c : RingSwitchCoins E S) :
    List (SwitchedClaim E) :=
  (List.finRange S.claims).map fun k => ⟨entryOr 0 (Vector.ofFn (cs k).tail), byteTables 16 (eqTable (c.points k)), c.batch k⟩

/-- **The basis summed against eq(point, ·)** over the slice at y, `sums` each claim's `columnSum` at the point: column j's
    weight is the claim's at element j times eq(x's last coordinates, y). -/
def basisSum [Extension E] (p : Packing E) (len ext : Nat) (sums : List (SwitchedClaim E × Vector (Wide E) 128)) (y : Nat) : Wide E :=
  sums.foldl (fun acc (cl, a) =>
    let high := eqAt (fun j : Fin ext => cl.tail (len + j.val)) y
    acc + Fin.foldl 128 (fun acc j => acc + a[j] * p.weigh cl.tables (p.basis j * high)) (0 : Wide E) * cl.batch) 0

/-- **`basisAt` of the ring switch's basis at a point followed by y's bits**, for y below 2^ext, from the columns' sums.
    Where the point has not the basis's length it builds the basis. `switchBasis` is the whole table, which the prover
    folds; an entry of it from these sums would cost 128 columns. -/
def switchedBasis [Inv E] [Extension E] (p : Packing E) {A : Type} (S : Constraints) (cs : Fin S.claims → Claim E A S)
    (c : RingSwitchCoins E S) (n ext : Nat) : BasisSums E := fun point =>
  let sums := if point.length + ext = n ∧ n = S.m - 7 then
    (switchedClaims S cs c).map fun cl => (cl, columnSum p cl.tail point 0) else []
  memo (2 ^ ext) fun y => if point.length + ext = n ∧ n = S.m - 7 ∧ y < 2 ^ ext then basisSum p point.length ext sums y else
    let basis := switchBasis p S cs c
    basisAt n (entryOr 0 basis) (point ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide E) else 0)

/-- The basis as the sums the opening reads of it, `switchedBasis`. -/
abbrev basisSums [Inv E] [Extension E] (p : Packing E) (S : Constraints) : BasisForm E S :=
  ⟨BasisSums E, fun cs c => switchedBasis p S cs c (S.m - 7) (lastCols S.m)⟩

/-- **The parts from tables**: a given folded row, and the basis as its sums. At `foldedRow` the checks on them are the
checks (`equations_tables`, `checkMaskedRepetition_tables`). -/
def tableParts [Inv E] [Extension E] (p : Packing E) (S : Constraints) (fold : RowFold E S) : CheckParts E S :=
  ⟨fold, basisSums p S, id⟩

end Constructions.FlockTyped
