module

public import Flock.Merkle
public import Proofs.Constructions.FlockTyped.WordPacking

/-! The deployed salted Flock row hash and its binary node hash. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (MerkleScheme)

/-- The number whose bits below 8 are b's. -/
def byteVal (b : Nat → Bool) : Nat := (List.range 8).foldl (fun acc k => acc + if b k then 2 ^ k else 0) 0

/-- The bytes a salt's bits spell, byte i's bit k at 8i + k. -/
def saltOf (s : List Bool) : ByteArray :=
  let bits := s.toArray
  ⟨Array.ofFn (n := bits.size / 8) fun i => (byteVal fun k => bits.getD (8 * i.val + k) false).toUInt8⟩

/-- `hm96-sha512/v1`'s node. -/
abbrev hmNode : ByteArray → ByteArray → ByteArray := MerkleScheme.hm96Sha512.node

/-- `hm96-sha512/v1`'s leaf on the row's packed words and the salt's bytes. -/
def hmLeaf (row : List Word) (salt : List Bool) : ByteArray :=
  MerkleScheme.hm96Sha512.leaf (row.map packing.pack).toArray (saltOf salt)

end Constructions.FlockTyped.Deployed
