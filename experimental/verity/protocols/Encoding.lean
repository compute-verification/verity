import verity.protocols.Message
namespace Verity

/-- Construct the payload once at send time with Thunk.pure. Reading
    a bit uses the shared payload. Delay expensive work only until send. -/
abbrev Packed (n : Nat) := Thunk (Bits n)
@[inline] def Packed.get {n} (m : Packed n) : Bits n := Thunk.get m

variable {n w : Nat}

/-- Take a bit from already computed words. Keep the table outside
    the lookup, so a bit read never runs the word producer again. -/
private def readBit (words : Vector (Vector Bool w) n) (i : Fin (n*w)) : Bool :=
  have hw : w > 0 := Nat.pos_of_ne_zero fun e => by have := i.isLt; simp [e] at this
  (words[i.val / w]'((Nat.div_lt_iff_lt_mul hw).mpr i.isLt)).get ⟨_,Nat.mod_lt i.val hw⟩

def pack (xs : Fin n → Vector Bool w) : Packed (n*w) :=
  let words := Vector.ofFn xs
  .pure (readBit words)

def word (x : Bits (n*w)) (j : Fin n) : Bits w := fun i =>
  x ⟨j.val*w + i.val,Nat.lt_of_lt_of_le (Nat.add_lt_add_left i.isLt _)
    (by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right w j.isLt)⟩

theorem get_ofFn (f : Bits w) : (Vector.ofFn f).get = f := by
  funext j
  exact Vector.getElem_ofFn (h := j.isLt)

@[simp] theorem word_pack (xs : Fin n → Vector Bool w) (j : Fin n) :
    word (pack xs).get j = (xs j).get := by
  funext i
  have hw : w > 0 := Nat.lt_of_le_of_lt (Nat.zero_le _) i.isLt
  unfold pack word
  simp only [Packed.get, Thunk.get, Thunk.pure]
  unfold readBit
  simp only [Vector.getElem_ofFn,Nat.mul_comm j.val w, Nat.mul_add_div hw, Nat.div_eq_of_lt i.isLt,
    Nat.add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt i.isLt]
end Verity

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
