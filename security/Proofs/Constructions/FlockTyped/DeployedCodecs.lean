module

public import Proofs.Constructions.FlockTyped.MessageCodecs
public import Proofs.Constructions.FlockTyped.DrawsBack
public import Proofs.Constructions.FlockTyped.ConversationCompleteness

/-! **The deployed codecs**: a number of F128 as its 128 bits under the deployed packing, a digest as the 512 bits of its
64 bytes. They write their widths and read back what they write (`deployed_codecs`), so completeness of the
conversation's run at a circuit statement holds with no hypothesis on a codec
(`conversation_statement_complete_deployed`). -/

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

/-- **The deployed codecs** write 128 and 512 bits and read back what they write; the laws that take `Codecs`
(`verdictAt_iff`, `response_honest`, `maskedVerdictAt_iff`) apply here. The digest is `ByteDigest 64`, the byte strings of size 64, and
not the deployed verifier's `ByteArray`, and `node` and `leaf` below are arbitrary functions into it: nothing here is
stated of the deployed hash. `Example/Converse.lean` runs at the deployed hash, its 64 bytes in this type. -/
theorem deployed_codecs : Codecs numberCodec 128 digestCodec 512 :=
  ⟨number_length,number_back,bytes_length 64,roundtrip digestCodec (Format.bytes 64) rfl (reads_bytes 64)⟩

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit) (ω : ℕ → F128)
  (node : ByteDigest 64 → ByteDigest 64 → ByteDigest 64) (leaf : List Word → List Bool → ByteDigest 64) (saltBits : ℕ)
  (low : F128 → ℕ)

/-- **The conversation is complete for circuit statements, at the deployed codecs**, for any hashes to 64 bytes. -/
theorem conversation_statement_complete_deployed (least : ℕ) (large : 22 ≤ least) (small : least ≤ 35)
    (fits : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ 35) :
    ConversationCompleteness numberCodec 128 digestCodec 512 D RowOp.eval commit (constraints C · least)
      (encode C · least) lagrange skip pinned packing ω node leaf saltBits low s
      (uniformDraws everyNumber saltBits (constraints C s least))
      ((uniformDraws everyNumber saltBits (constraints C s least)).length / 2 ^ 122) :=
  conversation_statement_complete numberCodec 128 digestCodec 512 C s ω node leaf saltBits low deployed_codecs least large
    small fits

end Deployed

end Constructions.FlockTyped
