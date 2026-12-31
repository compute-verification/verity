module

public import constructions.FlockTyped.Digests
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

theorem codec_back {V : Type} {f : Format V} {x : V} (reads : Reads (Draws.next f) (f.write x) x) :
    f.codec.decode (f.codec.encode x) = some x := by
  have h := reads []
  simp only [Draws.next, StateT.run, List.append_nil] at h
  simp [Format.codec, h]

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

/-- A number of the deployed field, written as its bits, the coefficient of 1 first. -/
def numberCodec : Codec F128 := (Format.word.map packing.pack packing.bit).codec

/-- A digest of the deployed hash, written as its 64 bytes' bits. -/
def digestCodec : Codec (ByteDigest 64) := (Format.bytes 64).codec

/-- **The deployed codecs** write 128 and 512 bits and read back what they write; the laws that take `Codecs`
(`run_law`, `honest_law`, `masked_run_law`) apply here. The digest is `ByteDigest 64`, the byte strings of size 64, and
not the deployed verifier's `ByteArray`, and `node` and `leaf` below are arbitrary functions into it: nothing here is
stated of the deployed hash. `Example/Converse.lean` runs at the deployed hash, its 64 bytes in this type. -/
theorem deployed_codecs : Codecs numberCodec 128 digestCodec 512 where
  long e := bits_length 128 (packing.bit e)
  back e := by
    unfold numberCodec
    exact codec_back (reads_map _ _ (packing_facts.pack_bit e) (reads_word _))
  longDigest d := bytes_length 64 d
  backDigest d := by
    unfold digestCodec
    exact codec_back (reads_bytes 64 d)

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
