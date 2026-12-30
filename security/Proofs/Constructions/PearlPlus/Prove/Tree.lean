module

public import PouwPearlPlus.Open

/-!
# Salts and trees

Every value the prover commits is a row or a tile's digest followed by a 192-byte hiding salt, a leaf of a deployed tree
(`PouwCommit.RowsDomain`). `tree` builds one and keeps what an opening reads: the values, the salts, and every node.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Prove

open PouwCommit PouwVerifier.PearlPlus
open FlockSoundness.Randomness (derive block)

/-- A sequence of 192-byte hiding salts, by leaf number. No leaf number is used twice. -/
abbrev Tape := Nat → ByteArray

/-- The deployed device prover's sequence under a secret (`PassSalts`): leaf i's salt is blocks 3i, 3i + 1 and 3i + 2 of the
secret's stream. -/
def tape (secret : ByteArray) : Tape :=
  let key := derive secret "verity/pearl-c/hm96-salts/v1" []
  fun i => block key [.str "s"] (3 * i) ++ block key [.str "s"] (3 * i + 1) ++ block key [.str "s"] (3 * i + 2)

/-- A committed table: its rows as stored, its leaves' salts, its nodes level by level from the padded leaves up (the
layout `pathOf` reads), and its root. -/
structure Tree where
  rows : ByteArray
  salts : ByteArray
  nodes : ByteArray
  root : ByteArray
  deriving Inhabited

def join (xs : Array ByteArray) : ByteArray := xs.foldl (· ++ ·) ByteArray.empty

/-- The tree over `values`, leaf i salted by `salts i`. `rows` is the values as the prover stores them. -/
def tree (domain : Except String RowsDomain) (schema : String) (rows : ByteArray) (values : Array ByteArray)
    (salts : Tape) : Except String Tree := do
  let d ← domain
  let ys := (Array.range values.size).map salts
  let committed ← salted values ys
  let leaves ← (Array.range committed.size).mapM fun i => d.leaf i schema committed[i]!
  let levels := d.frame.fv3.levels leaves
  let some root := levels.back?.bind (·[0]?) | throw "a tree has a leaf"
  pure ⟨rows, join ys, join (levels.map join), root⟩

/-- The tree over the rows of a table of `count` rows of `width` BF16 words, each committed as its FP32 words. -/
def rowTree (binding : ByteArray) (owner : Int) (count width : Nat) (rows : ByteArray) (salts : Tape) :
    Except String Tree :=
  tree (rowsDomain binding owner count HM96 false) ROW_SCHEMA rows ((Array.range count).map (f32Row rows width)) salts

end Verity.Constructions.PearlPlus.Prove
