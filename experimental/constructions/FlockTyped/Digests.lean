module

public import constructions.FlockTyped.Format
public import verity.protocols.Encoding

/-! Digests of a fixed number of bytes, and how one is written: its bits, each byte's least significant first. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- A digest of n bytes. -/
abbrev ByteDigest (n : Nat) := {b : ByteArray // b.size = n}

instance (n : Nat) : Inhabited (ByteDigest n) := ⟨⟨Array.replicate n 0⟩, by simp [ByteArray.size]⟩

/-- A digest of n bytes, as its 8n bits (Core's `Bits.ofBytes`, back by `Bits.toBytes`). -/
def Format.bytes (n : Nat) : Format (ByteDigest n) :=
  (Format.vector .bit (8 * n)).map (fun b => ⟨Bits.toBytes b, by rw [Bits.toBytes_size]; omega⟩)
    fun d i => Bits.ofBytes d.1 (i.cast (by rw [d.2]))

end Constructions.FlockTyped
