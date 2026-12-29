module

public import verity.protocols.Encoding

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Flock

-- A proof request has tag 5, a UTF-8 table name, a repetition number
-- and the proof. Fields are length-prefixed with little-endian u32s.
private def word (x : Nat) : ByteArray :=
  ⟨Array.ofFn fun i : Fin 4 => (x >>> (8 * i.val)).toUInt8⟩

private def header (table : String) (rep : Nat) : Option ByteArray := do
  let name := table.toUTF8
  guard (name.size < 2^32 && rep < 2^32)
  return ByteArray.mk #[5] ++ word name.size ++ name ++ word rep

def encodeProof (bound : Nat) (table : String) (rep : Nat) (proof : ByteArray) :
    Option (Bits (8 * bound)) := do
  let tag ← header table rep
  guard (proof.size < 2^32 && tag.size + 4 + proof.size ≤ bound)
  let frame := tag ++ word proof.size ++ proof
  return fun i => (frame[i.val/8]?.getD 0).toBitVec.getLsbD (i.val%8)

/-- The schedule fixes the table and repetition. Compare their encoding
    directly and require zero padding after the exact payload. -/
def decodeProof (bound : Nat) (table : String) (rep : Nat) (msg : Bits (8 * bound)) :
    Except String ByteArray := do
  let some tag := header table rep | throw "invalid stream"
  let frame := Bits.toBytes msg
  if frame.extract 0 tag.size != tag then throw "incorrect stream"
  let start := tag.size + 4
  if start > frame.size then throw "missing length"
  let size := (List.range 4).foldr (fun i n => (frame[tag.size+i]?.getD 0).toNat + 256*n) 0
  let stop := start + size
  if stop > frame.size then throw "truncated proof"
  for i in [stop:frame.size] do
    if frame[i]? != some 0 then throw "nonzero padding"
  return frame.extract start stop

end Verity.Flock
