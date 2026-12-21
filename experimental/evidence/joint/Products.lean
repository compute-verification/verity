import Rows
import Constructions.Accounting.Compute
import Constructions.Accounting.Memory
import PousVerifier.Challenge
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

/-- The input and output ports use the same numbering as the Flock table.
    Widen BF16 to FP32 exactly by supplying the low sixteen zero bits. -/
def operands (body openings : ByteArray) : Except String Operands := do
  unless body.size == 96*128 && openings.size == 48*320 do throw "row layout"
  let mut rows := #[]
  for j in [:48] do
    let i := if j < 16 then 3*j+1 else 3*(j-16)+2
    let value := openings.extract (320*j) (320*j+128)
    let blind := openings.extract (320*j+128) (320*(j+1))
    unless _root_.Rows.commit value blind == some (body.extract (128*i) (128*(i+1))) do
      throw "RoPE opening"
    rows := rows.push value
  let product : Nat → Except String (ByteArray × ByteArray) := fun j => do
    let some part := Example.Projection.circuit.query [1,j] | throw "missing product"
    unless part.inputs.length == 2*k do throw "port count"
    let mut data := ByteArray.emptyWithCapacity (8*k)
    for g in part.inputs do
      let i := if Example.Projection.registered g then (g.val-2048)/64
        else if 4096 ≤ g.val && g.val < 6144 then 16+(g.val-4096)/64 else 48
      let some b := rows[i]? | throw "undisclosed source"
      let offset := 2*(g.val%64)
      data := (((data.push 0).push 0).push b[offset]!).push b[offset+1]!
    pure (data.extract 0 (4*k), data.extract (4*k) (8*k))
  let (a,right) ← product 0
  let (b,other) ← product 1
  unless right == other do throw "different registered operands"
  return ⟨right,fun j => if j == 0 then a else b⟩

structure Store where
  reg : Registration
  blocks : Array ByteArray
  leaves : Array ByteArray

def register (encoded right : ByteArray) : Except String Store := do
  unless encoded.size == 88 + 8*BLOCK_BYTES do throw "store size"
  let blocks := (Array.range 8).map fun j => encoded.extract (88+j*BLOCK_BYTES) (88+(j+1)*BLOCK_BYTES)
  let params : PousVerifier.P2.Params := ⟨W,C0,4,2⟩
  let expected ← PousVerifier.Commit.commit params (right ++ Poub.zeros (params.wBytes-right.size))
  unless expected == encoded.extract 0 64 do throw "registered operand"
  let (reg,leaves) ← P2Store.register "cpu".toUTF8 expected (encoded.extract 64 88) blocks
  return ⟨reg,blocks,leaves⟩

def memory (store : Store) (seed : ByteArray) (position : Bool) : Except String Bool := do
  let s ← bits 64 seed
  let r := store.reg
  let id := PousVerifier.Challenge.auditId seed (Poub.zeros 32) 0
  let key := PousVerifier.Challenge.auditKey seed id (Poub.zeros 32) r.root r.salt
  let some j := PousVerifier.Challenge.index key r.blocks 0 | throw "memory request"
  if h : j < 8 then
    let x : ∀ p, P2Store.input p
      | prover => (store.blocks,store.leaves,Poub.zeros Poub.SALT_BYTES)
      | attester 0 => (r,⟨j,h⟩,s,fun _ => position)
      | verifier | attester (_+1) => ()
    let a := P2Store.protocol (O := Done)
    return a.run x (a.order.assign (fun _ => ()) (fun _ => false))
  else throw "memory index"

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

def tile (p : Product) : Except String Bool := do
  let w ← bits size p.wire
  return (PearlPlus.protocol (O := Done)).run (Parties.inputs p.roots w) ()

def batch (rows : Operands) (salt : ByteArray) (products : Fin 2 → Product) : Except String Unit := do
  for j in List.finRange 2 do
    let p := products j
    unless p.roots.salt == salt && p.roots.b == (products 0).roots.b &&
        PearlPlus.opens p.wire (rows.left j) rows.right do throw "operand correspondence"
    unless ← tile p do throw "Pearl+ tile"

end Joint
