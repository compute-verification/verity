module

public import evidence.legacy.Verity
public import evidence.legacy.PoUS
public import evidence.legacy.PoUB
public import verity.protocols.Encoding
public import Poub.P2
public import PousVerifier.Setup

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Eight encoded blocks, two groups, one receipt leaf. The clock is outside this opening check. -/
open Verity Poub Poub.P2 PousVerifier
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

private def fixed (n : Nat) (b : ByteArray) : Packed (8*n) :=
  if h : b.size = n then .pure (Bits.ofBytes b ∘ Fin.cast (by rw [h]))
  else .pure (panic! "unexpected fixed message size")

private def pathAt (b : ByteArray) (off : Nat) :=
  (Array.range 3).map fun i => b.extract (off+i*64) (off+(i+1)*64)

abbrev width := BLOCK_BYTES + 3*64

private def response (blocks leaves : Array ByteArray) (j : Nat) :=
  (Merkle.path leaves j).foldl (· ++ ·) blocks[j]!

private def pass (blocks : Array ByteArray) (seed : ByteArray) (rows : Nat) :=
  let signs := unitSigns seed rows
  let parts := (Array.range 8).map fun j => blockPartial signs (j%4) blocks[j]!
  let receipt := fun g => unitReceipt seed g (int32s (total rows (parts.extract (4*g) (4*g+4))))
  receipt 0 ++ receipt 1

private def index (q : Bits 3) := (Bits.toBytes q)[0]!.toNat

def readBlock (blocks leaves : Array ByteArray) (q : Bits 3) : Packed (8*width) :=
  fixed width (response blocks leaves (index q))

def checkBlock (reg : Poub.P2.Registration) (j : Fin 8) (q : Bits 3) (r : Bits (8*width)) : Bool :=
  let b := Bits.toBytes r
  supported reg && index q == j.val && reg.checkPath j.val (b.extract 0 BLOCK_BYTES) (pathAt b BLOCK_BYTES)

abbrev size := 4*width + 128 + SALT_BYTES

def root (blocks : Array ByteArray) (blind : ByteArray) (s : Bits 512) : Packed 512 :=
  let seed := Bits.toBytes s
  let d := treeDomain seed (Plan.whole 2)
  fixed 64 (d.root #[d.leaf 0 0 SCHEMA (hidden (pass blocks seed 16) blind)])

def openPass (blocks leaves : Array ByteArray) (blind : ByteArray) (s : Bits 512)
    (q : Bits 1) : Packed (8*size) :=
  let start := if q 0 then 4 else 0
  let group := (Array.range 4).foldl (fun b j => b ++ response blocks leaves (start+j)) ByteArray.empty
  fixed size (group ++ pass blocks (Bits.toBytes s) 16 ++ blind)

def checkPass (reg : Poub.P2.Registration) (s root : Bits 512) (q : Bits 1) (r : Bits (8*size)) : Bool :=
  let b := Bits.toBytes r
  let p : Nat := if q 0 then 1 else 0
  let data := (Array.range 4).map fun j => b.extract (j*width) (j*width+BLOCK_BYTES)
  let paths := (Array.range 4).map fun j => pathAt b (j*width+BLOCK_BYTES)
  let o := Poub.P2.Opening.mk 0 p data paths (b.extract (4*width) (4*width+128))
    (b.extract (4*width+128) size) #[]
  supported reg && (Poub.P2.checkOpening reg (Bits.toBytes s) (Plan.whole 2) (Bits.toBytes root) 0 p o).isNone

/-- The attester receives the seed and the registration. The prover only
    needs access to the encoded blocks and their authentication paths. -/
structure Encoded where
  blocks : Array ByteArray
  leaves : Array ByteArray
  blind : ByteArray

def protocol {I : Exchange.Inputs} (data : I Exchange.prover → Encoded)
    (reg : I Exchange.memoryAttester → Poub.P2.Registration)
    (idx : Exchange.Expr (I Exchange.memoryAttester → Option (Fin 8)))
    (seed : Exchange.Expr (I Exchange.memoryAttester → Bits 512))
    (position : Bool) : Exchange.Script I Unit := do
  Exchange.pous Exchange.prover Exchange.memoryAttester 1 (fun _ => (fun f r => (f r).map fun j i => j.val.testBit i.val) <$> idx :
      Fin 1 → Exchange.Expr (I Exchange.memoryAttester → Option (Bits 3)))
    (fun q w => readBlock (data w).blocks (data w).leaves q)
    (fun _ => (fun f q b r => (f r).any fun j => checkBlock (reg r) j q b) <$> idx)
  Exchange.poub Exchange.prover Exchange.memoryAttester seed
    (fun s w => root (data w).blocks (data w).blind s)
    (fun _ _ _ _ => position)
    (fun s q w =>
      let d := data w
      openPass d.blocks d.leaves d.blind s q)
    (pure fun s rt q b r => checkPass (reg r) s rt q b)

end Verity.P2Store
