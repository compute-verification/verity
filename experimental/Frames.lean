import PlainFlock

/- Plain Flock's last two messages are bounded in bytes. The fixed-width
   schedule adds zero bits only after each complete proof request. -/
namespace Verity.Flock

-- Tag 5, UTF-8 table, repetition, proof. All lengths and the repetition
-- occupy four little-endian bytes. FlockRun.proofOf permits any repetition.
private def frameSize (size : Nat) (byte : Nat → UInt8) : Option Nat := do
  guard (size ≥ 13 && byte 0 == 5)
  let length := fun i => (byte i).toNat + 256 * ((byte (i+1)).toNat +
    256 * ((byte (i+2)).toNat + 256 * (byte (i+3)).toNat))
  let name := length 1
  guard (13 + name ≤ size)
  let stop := 13 + name + length (9 + name)
  guard (stop ≤ size)
  let table := ByteArray.mk (Array.ofFn (n := name) fun i => byte (5+i.val))
  guard (String.fromUTF8? table).isSome
  return stop

def encodeFrame (bound : Nat) (raw : ByteArray) : Option (Bits (8 * bound)) := do
  guard (raw.size ≤ bound)
  guard (frameSize raw.size (fun i => raw[i]?.getD 0) == some raw.size)
  return fun i => (raw[i.val/8]?.getD 0).toBitVec.getLsbD (i.val%8)

private def decode (bound : Nat) (msg : Σ n, Bits n) : Option (Σ n, Bits n) := do
  let ⟨n,bits⟩ := msg
  guard (n == 8 * bound)
  let read := fun i => if h : i < n then bits ⟨i,h⟩ else false
  let byte := fun i => (List.range 8).foldl
    (fun b j => if read (8*i+j) then b + 2^j else b) (0 : Nat) |>.toUInt8
  let len ← frameSize bound byte
  for i in [8*len:n] do guard (!read i)
  if h : 8 * len ≤ n then return ⟨8*len,fun i => bits (i.castLE h)⟩ else none

def frames (bound : Nat) (h : History) : Option History := do
  guard (h.size ≥ 2)
  let a ← decode bound (← h[h.size-2]?)
  let b ← decode bound (← h[h.size-1]?)
  return (h.pop.pop.push a).push b

end Verity.Flock
