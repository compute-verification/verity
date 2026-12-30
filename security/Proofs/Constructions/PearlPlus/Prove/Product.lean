module

public import PouwPearlPlus.Rule

/-!
# The salted product of one call

The deployed check recomputes a tile from its rows by `Words.encode` (noise and forming), `Words.checked` (the products C̃
and the unsalted U) and `Words.leaf`. The prover runs the same functions on the whole call and cuts the tiles out.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words

/-- A call's formed operands, and its matrices C̃ and U. -/
abbrev Product := Ops × Checked

/-- Both the honest computation and the verifier use the original row indices.
    For the whole product the indices range over all rows of each operand. -/
def product (challenge rootB : ByteArray) (noise : FixedNoise) (index k : Nat)
    (rows : List Nat) (a : List ByteArray) (cols : List Nat) (b : List ByteArray) : Reject Product := do
  let ops ← encode challenge rootB noise index k rows a cols b
  pure (ops, ← checked ops)

/-- The tile of C̃ and U at `rows` × `cols`. -/
def Product.tile (p : Product) (rows cols : List Nat) : Checked :=
  let (_, words) := p
  let cut (x : Array (Array Nat)) := rows.toArray.map fun i => cols.toArray.map fun j => x[i]![j]!
  ⟨cut words.c, cut words.u⟩

/-- The useful output: the first `real` rows of U with the scales of its row and column divided out (`Rule.yOf`), as BF16
words, little-endian. -/
def Product.y (p : Product) (real : Nat) : Except String ByteArray := do
  let (ops, words) := p
  let mut out := ByteArray.empty
  for i in [0:real] do
    for j in [0:ops.b.alpha.size] do
      match Rule.yOf words.u[i]![j]! ops.a.alpha[i]! ops.b.alpha[j]! with
      | some y => out := out.push y.toUInt8 |>.push (y >>> 8).toUInt8
      | none => throw s!"y[{i}, {j}] leaves the finite range"
  pure out

/-- The rows below `count` that fail the per-row rules (`clear_work.declare`). They earn no credit. -/
def excluded (f : Formed) (count : Nat) : List Nat :=
  (List.range count).filter fun i => !Rule.rowPasses f.rho[i]! f.alpha[i]! f.x[i]!

/-- The call's record: `real` rows of A, `kept` channels, and every row that fails the rules excluded. No row is given up
voluntarily. -/
def Product.record (p : Product) (u : Matmul) (real kept : Nat) : UnitRecord :=
  let (ops, _) := p
  { matmul := u, realRows := real, kKept := kept, excludedA := excluded ops.a real, excludedB := excluded ops.b u.n }

end Verity.Constructions.PearlPlus.Prove
