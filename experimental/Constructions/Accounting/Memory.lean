import Bytes
import Devices
import Poub.P2
import PousVerifier.Setup

/- Eight encoded blocks, two groups, one receipt leaf. The clock is outside this opening check. -/
open Verity Party Poub Poub.P2 PousVerifier
namespace Verity.P2Store

/-- Decode the two segments against the prior commitment. The same
    authentication root then serves both audits. -/
def register (node commitment salt : ByteArray) (blocks : Array ByteArray) :
    Except String (Poub.P2.Registration × Array ByteArray) := do
  unless blocks.size == 8 do throw "expected eight encoded blocks"
  let params : PousVerifier.P2.Params := ⟨W,C0,4,2⟩
  let vk ← (Setup.verifierKeyFromEncoding params commitment salt
    #[blocks.extract 0 4, blocks.extract 4 8]).mapError (Setup.Refusal.message params)
  let reg ← Poub.P2.Registration.make? node W C0 EXPANDER 4 2 commitment salt vk.root 16
  return (reg,vk.leaves)

private def supported (r : Poub.P2.Registration) : Bool :=
  r.blocksPerSegment == 4 && r.segments == 2 && r.rows == 16

private def fixed (n : Nat) (b : ByteArray) : Message (8*n) :=
  if h : b.size = n then .pure (bitsOfBytes b ∘ Fin.cast (by rw [h]))
  else .pure (panic! "unexpected fixed message size")

private def pathAt (b : ByteArray) (off : Nat) :=
  (Array.range 3).map fun i => b.extract (off+i*64) (off+(i+1)*64)

private abbrev width := BLOCK_BYTES + 3*64

private def response (blocks leaves : Array ByteArray) (j : Nat) :=
  (Merkle.path leaves j).foldl (· ++ ·) blocks[j]!

private def pass (blocks : Array ByteArray) (seed : ByteArray) (rows : Nat) :=
  let signs := unitSigns seed rows
  let parts := (Array.range 8).map fun j => blockPartial signs (j%4) blocks[j]!
  let receipt := fun g => unitReceipt seed g (int32s (total rows (parts.extract (4*g) (4*g+4))))
  receipt 0 ++ receipt 1

def input : Inputs
  | prover => Array ByteArray × Array ByteArray × ByteArray
  | attester 0 => Poub.P2.Registration × Fin 8 × Bits 512 × Bits 1
  | _ => Unit

variable {O : Inputs}

private def index (q : Bits 3) := (bytesOfBits q)[0]!.toNat

def space : Protocol O input Done :=
  PoUS.protocol 1 3 (8*width)
    (fun (_,j,_,_) _ => .pure fun i => j.val.testBit i.val)
    (fun (blocks,leaves,_) q => fixed width (response blocks leaves (index q)))
    fun (reg,j,_,_) _ _ q r =>
      let b := bytesOfBits r
      supported reg && index q == j.val && reg.checkPath j.val (b.extract 0 BLOCK_BYTES) (pathAt b BLOCK_BYTES)

private abbrev size := 4*width + 128 + SALT_BYTES

def bandwidth : Protocol O input Done :=
  PoUB.protocol 512 512 1 (8*size)
    (fun (_,_,s,_) => .pure s)
    (fun (blocks,_,blind) s =>
      let seed := bytesOfBits s
      let d := treeDomain seed (Plan.whole 2)
      fixed 64 (d.root #[d.leaf 0 0 SCHEMA (hidden (pass blocks seed 16) blind)]))
    (fun (_,_,_,q) _ _ => .pure q)
    (fun (blocks,leaves,blind) s q =>
      let start := if q 0 then 4 else 0
      let group := (Array.range 4).foldl (fun b j => b ++ response blocks leaves (start+j)) ByteArray.empty
      fixed size (group ++ pass blocks (bytesOfBits s) 16 ++ blind))
    fun (reg,_,_,_) _ s root q r =>
      let b := bytesOfBits r
      let p : Nat := if q 0 then 1 else 0
      let data := (Array.range 4).map fun j => b.extract (j*width) (j*width+BLOCK_BYTES)
      let paths := (Array.range 4).map fun j => pathAt b (j*width+BLOCK_BYTES)
      let o := Poub.P2.Opening.mk 0 p data paths (b.extract (4*width) (4*width+128))
        (b.extract (4*width+128) size) #[]
      supported reg && (Poub.P2.checkOpening reg (bytesOfBits s) (Plan.whole 2) (bytesOfBits root) 0 p o).isNone

def protocol : Protocol O input Done := space.keepInput.andThen bandwidth

end Verity.P2Store
