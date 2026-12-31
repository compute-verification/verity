module

public import constructions.FlockTyped.Digests
public import Proofs.Constructions.FlockTyped.WordPacking

/-! Field and digest formats shared by live replay and its proofs. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128)

/-- A number of the deployed field, written as its bits, the coefficient of 1 first. -/
def numberCodec : Codec F128 := (Format.word.map packing.pack packing.bit).codec

/-- A digest of the deployed hash, written as its 64 bytes' bits. -/
def digestCodec : Codec (ByteDigest 64) := (Format.bytes 64).codec

end Constructions.FlockTyped.Deployed
