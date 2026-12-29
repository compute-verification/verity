import verity.protocols.Encoding
import Mathlib.Data.List.OfFn

/-!
# Messages as bytes

A byte string as a message and back (`bitsOf`, `bytes?`, `bytes?_bitsOf`), over Core's `Verity.bitsOfBytes`, and a
framed sequence of byte strings read back (`frames?`).
-/

set_option autoImplicit false

namespace Verity.Constructions

open Rounds (Message)

/-- A byte string as a message, each byte's first bit its least significant (`Verity.bitsOfBytes`). -/
def bitsOf (b : ByteArray) : Message := List.ofFn (Verity.bitsOfBytes b)

/-- A message of whole bytes, read in one pass, each byte's first bit its least significant. -/
def bytes? (m : Message) : Option ByteArray :=
  let bit (b : Bool) (i : Nat) : Nat := if b then 2 ^ i else 0
  let rec go : List Bool → ByteArray → Option ByteArray
    | [], acc => some acc
    | b0 :: b1 :: b2 :: b3 :: b4 :: b5 :: b6 :: b7 :: rest, acc =>
      go rest (acc.push (UInt8.ofNat
        (bit b0 0 + bit b1 1 + bit b2 2 + bit b3 3 + bit b4 4 + bit b5 5 + bit b6 6 + bit b7 7)))
    | _, _ => none
  go m (ByteArray.emptyWithCapacity (m.length / 8))

/-- The byte strings of a sequence, each after its length as eight big-endian bytes. -/
def frames? (b : ByteArray) : Option (List ByteArray) :=
  let rec go (fuel at_ : Nat) : Option (List ByteArray) :=
    match fuel with
    | 0 => none
    | fuel + 1 =>
      if at_ = b.size then some [] else
      if at_ + 8 ≤ b.size then
        let n := (b.extract at_ (at_ + 8)).foldl (fun n x => n * 256 + x.toNat) 0
        if at_ + 8 + n ≤ b.size then (go fuel (at_ + 8 + n)).map (b.extract (at_ + 8) (at_ + 8 + n) :: ·) else none
      else none
  go (b.size + 1) 0

/-! ## The round trip -/

/-- A byte's eight bits, least significant first, as `bitsOf` writes them. -/
def byteBits (x : UInt8) : List Bool := List.ofFn fun j : Fin 8 => x.toBitVec.getLsbD j

theorem ofNat_bits_lt : ∀ n < 256, UInt8.ofNat
    ((if n.toUInt8.toBitVec.getLsbD 0 then 2 ^ 0 else 0) + (if n.toUInt8.toBitVec.getLsbD 1 then 2 ^ 1 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 2 then 2 ^ 2 else 0) + (if n.toUInt8.toBitVec.getLsbD 3 then 2 ^ 3 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 4 then 2 ^ 4 else 0) + (if n.toUInt8.toBitVec.getLsbD 5 then 2 ^ 5 else 0) +
     (if n.toUInt8.toBitVec.getLsbD 6 then 2 ^ 6 else 0) + (if n.toUInt8.toBitVec.getLsbD 7 then 2 ^ 7 else 0)) =
      n.toUInt8 := by
  decide +kernel

theorem ofNat_bits (x : UInt8) : UInt8.ofNat
    ((if x.toBitVec.getLsbD 0 then 2 ^ 0 else 0) + (if x.toBitVec.getLsbD 1 then 2 ^ 1 else 0) +
     (if x.toBitVec.getLsbD 2 then 2 ^ 2 else 0) + (if x.toBitVec.getLsbD 3 then 2 ^ 3 else 0) +
     (if x.toBitVec.getLsbD 4 then 2 ^ 4 else 0) + (if x.toBitVec.getLsbD 5 then 2 ^ 5 else 0) +
     (if x.toBitVec.getLsbD 6 then 2 ^ 6 else 0) + (if x.toBitVec.getLsbD 7 then 2 ^ 7 else 0)) = x := by
  have h := ofNat_bits_lt x.toNat x.toNat_lt
  simpa using h

theorem byteBits_eq (x : UInt8) : byteBits x = [x.toBitVec.getLsbD 0, x.toBitVec.getLsbD 1, x.toBitVec.getLsbD 2,
    x.toBitVec.getLsbD 3, x.toBitVec.getLsbD 4, x.toBitVec.getLsbD 5, x.toBitVec.getLsbD 6, x.toBitVec.getLsbD 7] := rfl

theorem go_ofFn : ∀ (n : Nat) (f : Fin n → UInt8) (acc : ByteArray),
    bytes?.go (fun b i => if b then 2 ^ i else 0) (List.ofFn fun i => byteBits (f i)).flatten acc =
      some ⟨acc.data ++ Array.ofFn f⟩
  | 0, f, acc => by simp [bytes?.go]
  | n + 1, f, acc => by
    rw [List.ofFn_succ, List.flatten_cons, byteBits_eq (f 0)]
    simp only [List.cons_append, List.nil_append]
    rw [bytes?.go, ofNat_bits, go_ofFn n]
    congr 2
    rw [Array.ofFn_succ', ByteArray.data_push, ← Array.append_assoc]
    rfl

theorem bitsOf_eq (b : ByteArray) :
    bitsOf b = (List.ofFn fun i : Fin b.size => byteBits b[i]).flatten := by
  unfold bitsOf
  rw [List.ofFn_mul']
  congr 1
  refine congrArg _ (funext fun i => ?_)
  unfold byteBits Verity.bitsOfBytes
  refine congrArg _ (funext fun j => ?_)
  simp only [show (8 * i.val + j.val) / 8 = i.val by omega, show (8 * i.val + j.val) % 8 = j.val by omega]
  rfl

/-- **`bytes?` reads back what `bitsOf` writes.** -/
theorem bytes?_bitsOf (b : ByteArray) : bytes? (bitsOf b) = some b := by
  rw [bitsOf_eq]
  unfold bytes?
  rw [go_ofFn]
  congr 1
  refine ByteArray.ext ?_
  simp only [ByteArray.emptyWithCapacity]
  refine Array.ext (by simp; rfl) fun i h1 h2 => ?_
  simp [Array.getElem_append]
  rfl

theorem go_none : ∀ (l : List Bool) (acc : ByteArray), l.length % 8 ≠ 0 →
    bytes?.go (fun b i => if b then 2 ^ i else 0) l acc = none
  | [], _, h => absurd rfl h
  | _ :: _ :: _ :: _ :: _ :: _ :: _ :: _ :: rest, _, h => by
    rw [bytes?.go]; exact go_none rest _ (by simp only [List.length_cons] at h; omega)
  | [_], _, _ | [_, _], _, _ | [_, _, _], _, _ | [_, _, _, _], _, _ | [_, _, _, _, _], _, _
  | [_, _, _, _, _, _], _, _ | [_, _, _, _, _, _, _], _, _ => rfl

/-- **`bytes?` is Core's `Verity.bytesOfBits`** on a message of whole bytes, and none on any other. -/
theorem bytes?_eq (m : Message) : bytes? m = if m.length % 8 = 0 then some (Verity.bytesOfBits m.get) else none := by
  split
  case isTrue h =>
    have hs := Verity.bytesOfBits_size m.get
    have e : bitsOf (Verity.bytesOfBits m.get) = m := by
      refine List.ext_getElem (by simp only [bitsOf, List.length_ofFn]; omega) fun i h1 h2 => ?_
      simp only [bitsOf, List.getElem_ofFn, Verity.bitsOfBytes, ByteArray.getElem_eq_getElem_data, Verity.bytesOfBits,
        Array.getElem_ofFn, UInt8.toBitVec_ofBitVec, BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE, List.getD, List.getElem?_ofFn,
        show i % 8 < 8 by omega, show i / 8 * 8 + i % 8 = i by omega, h2, ↓reduceDIte,
        Option.getD_some, List.get_eq_getElem]
    exact (congrArg bytes? e.symm).trans (bytes?_bitsOf _)
  case isFalse h => exact go_none m _ h

end Verity.Constructions
