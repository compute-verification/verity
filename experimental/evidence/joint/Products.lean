import Rows
import Constructions.Accounting.Compute
import Store
import Examples.Projection

namespace Joint
open Verity Party PearlPlus
open Poub.P2

def bits (n : Nat) (b : ByteArray) : Except String (Bits (8*n)) :=
  if h : b.size = n then .ok (bitsOfBytes b ∘ Fin.cast (by rw [h]))
  else .error s!"expected {n} bytes"

structure Operands where
  right : ByteArray
  left : Fin 2 → ByteArray

open Example.RoPE in
private def productRows (j : Fin 2) : Except String (Array (Fin 96)) := do
  let d := Example.Projection.circuit
  let some part := d.query [1,j.val] | throw "missing product"
  let wire := fun (r : Fin 96) (w : Nat) =>
    (gate ⟨r.val/3,by omega⟩ ⟨r.val%3,by omega⟩ ⟨w%64,by omega⟩).castAdd 2
  let source := fun g => (Array.finRange 96).find? fun r => wire r 0 == g
  let some ids := resolveRows 64 source wire part.inputs.toArray | throw "partial RoPE row"
  unless ids.size * 64 == 2*k do throw "port count"
  return ids

/-- Open the common right operand once. Establish sharing by source identity
    before reading any values. Retain the order of both left operands. -/
def layout : Except String (Array (Fin 96)) := do
  let a ← productRows 0
  let b ← productRows 1
  let n := k/64
  let right := a.extract n a.size
  unless right == b.extract n b.size do throw "different registered sources"
  return right ++ a.extract 0 n ++ b.extract 0 n

def operands (body openings : ByteArray) : Except String Operands := do
  let ids ← layout
  unless body.size == 96*128 && openings.size == ids.size*320 do throw "row layout"
  let mut data := ByteArray.emptyWithCapacity (12*k)
  for i in ids, j in [:ids.size] do
    let value := openings.extract (320*j) (320*j+128)
    let blind := openings.extract (320*j+128) (320*(j+1))
    unless _root_.Rows.commit value blind == some (_root_.Rows.original body i) do
      throw "RoPE opening"
    -- Exact BF16 to FP32 widening.
    for w in [:64] do
      data := (((data.push 0).push 0).push value[2*w]!).push value[2*w+1]!
  return ⟨data.extract 0 (4*k),fun j => data.extract (4*k*(1+j.val)) (4*k*(2+j.val))⟩

def register (encoded right : ByteArray) : Except String Store := do
  let params : PousVerifier.P2.Params := ⟨W,C0,4,2⟩
  let expected ← PousVerifier.Commit.commit params (right ++ Poub.zeros (params.wBytes-right.size))
  Store.read encoded expected

structure Product where
  roots : Roots
  wire : ByteArray

def produce (rows : Operands) (salt : ByteArray) (i : Fin 2) : Except String Product := do
  let blind := fun x => ByteArray.mk (Array.replicate PouwCommit.HM96_SALT x)
  let (r,w) ← PearlPlus.prepare salt (rows.left i) rows.right (blind (i.val+1).toUInt8) (blind 3)
    (blind (i.val+4).toUInt8)
  return ⟨r,w⟩

def Product.encode (p : Product) :=
  p.roots.a ++ p.roots.b ++ p.roots.transcript ++ p.wire

def decodeProduct (salt b : ByteArray) : Except String Product := do
  unless b.size == 192+size do throw "product length"
  let r : Roots := ⟨salt,b.extract 0 64,b.extract 64 128,b.extract 128 192⟩
  return ⟨r,b.extract 192 b.size⟩

abbrev Tile := Parties (Roots × ByteArray × ByteArray) (Bits (8*size))

def tile : Protocol Done Tile Done :=
  proveTile Prod.fst fun (_,a,b) wire => opens wire a b

def products := tile.parallel tile

end Joint
