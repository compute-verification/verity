module

public import verity.protocols.Encoding
public import Mathlib.Data.List.OfFn

/-!
# Messages as bytes

A byte string as a message and back (`bitsOf`, `bytes?`), over Core's `Verity.Bits.ofBytes`, and a
framed sequence of byte strings read back (`frames?`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions

open Rounds (Message)

/-- A byte string as a message, each byte's first bit its least significant (`Verity.Bits.ofBytes`). -/
def bitsOf (b : ByteArray) : Message := List.ofFn (Verity.Bits.ofBytes b)

/-- A message of whole bytes, read in one pass, each byte's first bit its least significant. -/
def bytes? (m : Message) : Option ByteArray :=
  let bit (b : Bool) (i : Nat) : Nat := if b then 2 ^ i else 0
  let rec go : List Bool → ByteArray → Option ByteArray
    | [], acc => some acc
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest, acc =>
      go rest (acc.push (UInt8.ofNat
        (bit b0 0 + bit b1 1 + bit b2 2 + bit b3 3 + bit b4 4 + bit b5 5 + bit b6 6 + bit b7 7)))
    | _, _ => none
  go m (ByteArray.emptyWithCapacity (m.length / 8))

/-- The byte strings of a sequence, each after its length as eight big-endian bytes. -/
def frames? (b : ByteArray) : Option (List ByteArray) :=
  let rec go (fuel at_ : Nat) : Option (List ByteArray) :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
      if at_ = b.size then some [] else
      if at_ + 8 ≤ b.size then
        let n := (b.extract at_ (at_ + 8)).foldl (fun n x => n * 256 + x.toNat) 0
        if at_ + 8 + n ≤ b.size then (go fuel (at_ + 8 + n)).map (b.extract (at_ + 8) (at_ + 8 + n) :: ·) else none
      else none
  go (b.size + 1) 0

end Verity.Constructions
