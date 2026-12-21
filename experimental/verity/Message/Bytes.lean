import verity.Message.Basic

set_option autoImplicit false
namespace Verity

/-- The first bit of each byte is its least significant bit. Unused high bits are zero. -/
def bytesOfBits {n : Nat} (b : Bits n) : ByteArray :=
  ⟨Array.ofFn (n := (n+7)/8) fun i =>
    let xs := List.ofFn (n := 8) fun j =>
      if h : i.val*8+j.val < n then b ⟨_,h⟩ else false
    UInt8.ofBitVec ((BitVec.ofBoolListLE xs).cast (by simp [xs]))⟩

theorem bytesOfBits_size {n : Nat} (b : Bits n) : (bytesOfBits b).size = (n+7)/8 := by
  simp [bytesOfBits, ByteArray.size]

def bitsOfBytes (b : ByteArray) : Bits (8 * b.size) :=
  fun i => b[i.val / 8]'(by omega) |>.toBitVec.getLsbD (i.val % 8)

theorem bytesOfBits_bitsOfBytes (b : ByteArray) : bytesOfBits (bitsOfBytes b) = b := by
  apply ByteArray.ext_getElem (by rw [bytesOfBits_size]; omega)
  intro i hi h
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  rw [ByteArray.getElem_eq_getElem_data]
  simp only [bytesOfBits, Array.getElem_ofFn, UInt8.toBitVec_ofBitVec]
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE]
  simp only [List.getD, List.getElem?_ofFn, hj, ↓reduceDIte, Option.getD,
    show i*8+j < 8*b.size by omega, bitsOfBytes]
  simp [show (i * 8 + j) / 8 = i by omega, show (i * 8 + j) % 8 = j by omega]

/-- One canonical byte string per challenge, in schedule order. -/
def decodeBits (n : Nat) (b : ByteArray) : Option (Bits n) := do
  guard (b.size == (n+7)/8)
  let bits : Bits n := fun i => b[i.val/8]!.toBitVec.getLsbD (i.val%8)
  guard (bytesOfBits bits == b)
  return bits

end Verity
