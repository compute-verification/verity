module

public import constructions.Flock.Prover.Reduce
public import Proofs.Flock.Claims.Complete.Zk.Inner
public import constructions.Flock.Verifier.MerkleCheck

/-! Codeword rows, Merkle layers and ordered openings used by the deployed prover proofs. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local
export FlockComplete (Commit PadsZk InnerCommit xhats encodeRows)

theorem tabulated {α : Type} [Inhabited α] (f : Nat → α) {n i : Nat} (h : i < n) : ((Array.range n).map f)[i]! = f i := by
  rw [getElem!_pos _ i (by simpa using h)]
  simp

/-- Row q of a table's codeword: each lane is a column of the table. -/
def codeRow (lv : Level) (sv g : Array F128) (q : Nat) : Array F128 :=
  let xh := xhats sv q lv.cols
  (Array.range (2 ^ lv.lanes)).map fun l => sumF (2 ^ lv.cols) fun c => g[c * 2 ^ lv.lanes + l]! * xh[c]!

/-- The rows of a level's codeword. -/
def rowsOf (lv : Level) (row : Array F128 → Array F128 → Nat → Array F128) (g : Array F128) : Array (Array F128) :=
  (Array.range (2 ^ lv.d)).map (row (svTable (lv.cols + 1)) g)

variable (ms : MerkleScheme)

/-- The leaf of each row under its salt. -/
def leafLayer (n : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) : Array ByteArray :=
  (Array.range n).map fun q => ms.leaf rows[q]! salts[q]!

/-- The n nodes above a layer. -/
def above (n : Nat) (layer : Array ByteArray) : Array ByteArray :=
  (Array.range n).map fun i => ms.node layer[2 * i]! layer[2 * i + 1]!

/-- Layer h of the tree over 2^d leaves. -/
def layerAt (d : Nat) (bottom : Array ByteArray) : Nat → Array ByteArray
  | 0 => bottom
  | h + 1 => above ms (2 ^ (d - h - 1)) (layerAt d bottom h)

/-- The layers from the leaves to height w. -/
def layersTo (d : Nat) (bottom : Array ByteArray) (w : Nat) : Array (Array ByteArray) :=
  (Array.range (w + 1)).map (layerAt ms d bottom)

/-- The tree of a codeword, down from a cap of depth c. -/
def committed (c d : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) : Commit :=
  let bottom := leafLayer ms (2 ^ d) rows salts
  ⟨rows,salts,layersTo ms d bottom (d - c),layerAt ms d bottom (d - c)⟩

/-- The digest beside position p's climb at height h. -/
def siblingAt (layers : Array (Array ByteArray)) (p h : Nat) : ByteArray := (layers[h]!)[(p >>> h) ^^^ 1]!

/-- Query j added to the openings. -/
def answer (cm : Commit) (w : Nat) (positions : Array Nat) (j : Nat) (o : LevelProof) : LevelProof where
  rows := o.rows.push cm.rows[positions[j]!]!
  siblings := o.siblings ++ (Array.range w).map (siblingAt cm.layers positions[j]!)
  salts := if ms.saltBytes = 0 then o.salts else o.salts.push cm.salts[positions[j]!]!

/-- The openings of the first n positions. -/
def openings (cm : Commit) (w n : Nat) (positions : Array Nat) : LevelProof :=
  (List.range' 0 n).foldl (fun o j => answer ms cm w positions j o) ⟨#[],#[],#[]⟩

end Verity.Flock.Argument.Prover
