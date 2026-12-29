import PouwPearlPlus.Rule

/-!
# The salted product of one call

The deployed check recomputes a tile from its rows by `Words.encode` (noise and forming), `Words.checked` (the products C̃
and the unsalted U) and `Words.leaf`. The prover runs the same functions on the whole call and cuts the tiles out.
-/

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words

/-- A call's formed operands, and its matrices C̃ and U. -/
structure Product where
  ops : Ops
  words : Checked
  deriving Inhabited

/-- The product of the rows of A and of the fixed operand B (FP32 words) under the salt. -/
def product (salt rootB : ByteArray) (noise : FixedNoise) (index k : Nat) (a b : Array ByteArray) : Reject Product := do
  let ops ← encode salt rootB noise index k (List.range a.size) a.toList (List.range b.size) b.toList
  pure ⟨ops, ← checked ops⟩

/-- The tile of C̃ and U at `rows` × `cols`. -/
def Product.tile (p : Product) (rows cols : List Nat) : Checked :=
  let cut (x : Array (Array Nat)) := rows.toArray.map fun i => cols.toArray.map fun j => x[i]![j]!
  ⟨cut p.words.c, cut p.words.u⟩

/-- The useful output: the first `real` rows of U with the scales of its row and column divided out (`Rule.yOf`), as BF16
words, little-endian. -/
def Product.y (p : Product) (real : Nat) : Except String ByteArray := do
  let mut out := ByteArray.empty
  for i in [0:real] do
    for j in [0:p.ops.b.alpha.size] do
      match Rule.yOf p.words.u[i]![j]! p.ops.a.alpha[i]! p.ops.b.alpha[j]! with
      | some y => out := out.push y.toUInt8 |>.push (y >>> 8).toUInt8
      | none => throw s!"y[{i}, {j}] leaves the finite range"
  pure out

/-- The rows below `count` that fail the per-row rules (`clear_work.declare`). They earn no credit. -/
def excluded (f : Formed) (count : Nat) : List Nat :=
  (List.range count).filter fun i => !Rule.rowPasses f.rho[i]! f.alpha[i]! f.x[i]!

/-- The call's record: `real` rows of A, `kept` channels, and every row that fails the rules excluded. No row is given up
voluntarily. -/
def Product.record (p : Product) (u : Matmul) (real kept : Nat) : UnitRecord :=
  { matmul := u, realRows := real, kKept := kept, excludedA := excluded p.ops.a real, excludedB := excluded p.ops.b u.n }

end Verity.Constructions.PearlPlus.Prove
