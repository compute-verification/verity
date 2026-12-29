module

public import Commitments.Hm96
public import evidence.Constructions.Rows
public import verity.protocols.Encoding

@[expose] public section

/- The v1 row used by the plain hidden-output table. The commitment
   primitive is shared with the verifier. No session or table parser. -/
namespace Verity.Rows
open _root_.Flock

private theorem length512 (x : ByteArray) : (Sha512.hash x).size = 64 := by
  unfold Sha512.hash
  exact Array.size_ofFn

theorem lengthHM (x salt : ByteArray) :
    (Hm96.Default512.commitString x salt).size = 128 := by
  unfold Hm96.Default512.commitString
  simp only [ByteArray.size_append, length512]
  simp [ByteArray.size]

/-- Commit a row of 16-bit words with the original byte order and domain. -/
def hm96 (words : UInt32) : Commit (16 * words.toNat) 1536 1024 := fun opening =>
  let tag := Hm96.pad ("verity/sha512-row/v1".toUTF8.push 0 ++ ByteArray.mk #[1,16] ++ be32 words) 128
  let digest := Sha512.hash (tag ++ Bits.toBytes opening.value)
  let salt := Bits.toBytes opening.blind
  let raw := Hm96.Default512.commitString digest salt
  Vector.ofFn (Bits.ofBytes raw ∘ Fin.cast (by rw [show raw.size = 128 from lengthHM digest salt]))

end Verity.Rows
