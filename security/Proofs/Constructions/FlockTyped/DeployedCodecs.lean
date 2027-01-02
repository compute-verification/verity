module

public import Proofs.Constructions.FlockTyped.MessageCodecs
public import Proofs.Constructions.FlockTyped.DeployedPacking
public import Proofs.Constructions.FlockTyped.FormatLaw

/-! Round trips and widths for the deployed field and digest codecs. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Common

theorem bits_length (n : ℕ) (b : Fin n → Bool) : ((Format.vector .bit n).write b).length = n :=
  (length_writeVector Format.bit 1 (fun _ => rfl) n b).trans (Nat.mul_one n)

theorem toBytes_cast (b : ByteArray) (n : ℕ) (size : b.size = n) :
    Bits.toBytes (fun i : Fin (8 * n) => Bits.ofBytes b (i.cast (by rw [size]))) = b := by
  subst size
  exact Bits.toBytes_ofBytes b

theorem bytes_length (n : ℕ) (d : ByteDigest n) : ((Format.bytes n).write d).length = 8 * n := bits_length _ _

theorem reads_bytes (n : ℕ) (d : ByteDigest n) : Reads (Draws.next (Format.bytes n)) ((Format.bytes n).write d) d :=
  reads_map _ _ (Subtype.ext (toBytes_cast d.1 n d.2)) (reads_next_vector _ reads_bit _ _)

namespace Deployed
open _root_.Flock (F128)

-- Legacy proofs also supply a default for the same subtype of byte arrays.
-- Use the codec's zero bytes consistently, regardless of import order.
attribute [scoped instance high] instInhabitedByteDigest

private theorem roundtrip {α : Type} (c : Codec α) (f : Format α) (eq : c = f.codec)
    (h : ∀ x, Reads (Draws.next f) (f.write x) x) : ∀ x, c.decode (c.encode x) = some x := by
  subst c
  exact fun x => codec_back (h x)

theorem number_length (x : F128) : (numberCodec.encode x).length = 128 :=
  bits_length 128 (packing.bit x)

theorem number_back : ∀ x, numberCodec.decode (numberCodec.encode x) = some x :=
  roundtrip numberCodec (Format.word.map packing.pack packing.bit) rfl
    (fun x => reads_map packing.pack packing.bit (packing_facts.pack_bit x) (reads_word _))

/-- Field elements occupy 128 bits and digests occupy 512 bits.
Both round trips are independent of the choice of hash. -/
theorem deployed_codecs : Codecs numberCodec 128 digestCodec 512 :=
  ⟨number_length,number_back,bytes_length 64,roundtrip digestCodec (Format.bytes 64) rfl (reads_bytes 64)⟩

end Deployed

end Constructions.FlockTyped
