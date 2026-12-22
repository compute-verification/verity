import Proofs.Flock.Chain.RefineSound
import Proofs.Flock.Claims.Complete.Json.Decode
import Proofs.Flock.Claims.Bridge.Custody
import Proofs.Flock.Soundness.Discharge.Exec.VerifyK

/-!
# The record reads back

`RecordReads` (`RefineSound.lean`) at the wire the record uses: whatever messages a session holds, the record
`record s` writes from their bytes decodes only to a session that holds them.

* **`wire`**: the bits of a coin as field elements. An element is sixteen bytes, least significant byte and bit
  first; the record writes its hexadecimal digits from the most significant one, and `Record.decode` reads those.
-/

set_option autoImplicit false

namespace FlockChain

open Verity Verity.Flock.Argument FlockSoundness.Refine FlockLevel3
open FlockComplete.JsonRT (unhex_hexOf f128OfHex_toHex be8 toHex_toList hexOf_toList)
open _root_.Flock (hexOf unhex f128OfHex F128)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

/-! ## The wire -/

/-- The element sixteen bytes write, most significant byte first: what `f128OfHex` reads of their hexadecimal. -/
def f128OfBytes (b : ByteArray) : F128 := (f128OfHex (hexOf b)).toOption.getD default

theorem f128OfHex_hexOf {b : ByteArray} (h : b.size = 16) : f128OfHex (hexOf b) = .ok (f128OfBytes b) := by
  obtain ⟨a, ha⟩ : ∃ a, f128OfHex (hexOf b) = .ok a := by
    unfold f128OfHex
    rw [unhex_hexOf]
    simp only [bind, Except.bind]
    rw [show (b.size != 16) = false by simp [h]]
    exact ⟨_, rfl⟩
  rw [f128OfBytes, ha]
  rfl

theorem f128OfBytes_be8 (a : F128) : f128OfBytes ⟨(be8 a.hi ++ be8 a.lo).toArray⟩ = a := by
  have e : a.toHex = hexOf ⟨(be8 a.hi ++ be8 a.lo).toArray⟩ := by
    apply String.toList_inj.1
    rw [toHex_toList, hexOf_toList]
  rw [f128OfBytes, ← e, f128OfHex_toHex]
  rfl

attribute [irreducible] f128OfBytes

/-- The field element 128 bits carry: sixteen bytes, least significant byte and bit first. -/
def elementOf (c : Fin 128 → Bool) : 𝔽 := GF128.of (f128OfBytes ⟨(bytesOfBits c).data.reverse⟩)

theorem bytesOfBits_cast {n n' : ℕ} (h : n = n') (b : Bits n') :
    bytesOfBits (fun i : Fin n => b (Fin.cast h i)) = bytesOfBits b := by
  subst h
  rfl

theorem elementOf_surjective : Function.Surjective elementOf := by
  intro a
  let le : ByteArray := ⟨(be8 (GF128.val a).hi ++ be8 (GF128.val a).lo).toArray.reverse⟩
  have hsz : 128 = 8 * le.size := by simp [le, be8, ByteArray.size]
  refine ⟨fun i => bitsOfBytes le (Fin.cast hsz i), ?_⟩
  unfold elementOf
  rw [bytesOfBits_cast hsz, bytesOfBits_bitsOfBytes]
  show GF128.of (f128OfBytes ⟨(be8 _ ++ be8 _).toArray.reverse.reverse⟩) = a
  rw [Array.reverse_reverse, f128OfBytes_be8]
  rfl

/-- 128 bits are one field element. -/
noncomputable def element : (Fin 128 → Bool) ≃ 𝔽 :=
  Equiv.ofBijective elementOf ((Fintype.bijective_iff_surjective_and_card _).2 ⟨elementOf_surjective, by
    rw [card_F]
    simp⟩)

theorem element_apply (c : Fin 128 → Bool) : element c = elementOf c := rfl

/-- Bit `128 i + j` of `128 n` bits is bit `j` of element `i`. -/
def blocks (n : ℕ) : (Fin (128 * n) → Bool) ≃ (Fin n → Fin 128 → Bool) :=
  (Equiv.arrowCongr ((finProdFinEquiv (m := n) (n := 128)).trans (finCongr (Nat.mul_comm n 128))).symm
    (Equiv.refl Bool)).trans (Equiv.curry (Fin n) (Fin 128) Bool)

theorem blocks_apply (n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) (j : Fin 128) :
    blocks n c i j = c ⟨128 * i.val + j.val, by omega⟩ := by
  show c _ = c _
  congr 1
  apply Fin.ext
  simp [finProdFinEquiv, Nat.add_comm]

theorem point_bound {mPts k t j : ℕ} (hk : k < 2) (ht : t < mPts) (hj : j < 128) :
    128 * (mPts * k + t) + j < 128 * (2 * mPts) := by
  have : mPts * k + t < 2 * mPts := by interval_cases k <;> omega
  omega

/-- The elements of `128 n` bits: element `i` is bits `128 i` to `128 i + 127`. -/
noncomputable def elements (n : ℕ) : (Fin (128 * n) → Bool) ≃ (Fin n → 𝔽) :=
  (blocks n).trans (Equiv.arrowCongr (Equiv.refl (Fin n)) element)

theorem elements_apply (n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) :
    elements n c i = elementOf fun j => c ⟨128 * i.val + j.val, by omega⟩ := by
  show elementOf (blocks n c i) = _
  congr 1
  funext j
  exact blocks_apply n c i j

/-- **The record's wire**: element `i` of a round's coins is bits `128 i` to `128 i + 127`, and coordinate `t` of
link point `k` is element `mPts k + t` of the link coin. -/
noncomputable def wire (mPts : ℕ) : Wire mPts where
  coins := elements
  point := (elements (2 * mPts)).trans
    ((Equiv.arrowCongr (finProdFinEquiv (m := 2) (n := mPts)).symm (Equiv.refl 𝔽)).trans
      (Equiv.curry (Fin 2) (Fin mPts) 𝔽))

theorem wire_coins (mPts n : ℕ) (c : Fin (128 * n) → Bool) (i : Fin n) :
    (wire mPts).coins n c i = elementOf fun j => c ⟨128 * i.val + j.val, by omega⟩ :=
  elements_apply n c i

theorem wire_point (mPts : ℕ) (c : Fin (128 * (2 * mPts)) → Bool) (k : Fin 2) (t : Fin mPts) :
    (wire mPts).point c k t =
      elementOf fun j => c ⟨128 * (mPts * k.val + t.val) + j.val, point_bound k.isLt t.isLt j.isLt⟩ := by
  show elements (2 * mPts) c (finProdFinEquiv (k, t)) = _
  rw [elements_apply]
  congr 1
  funext j
  congr 1
  apply Fin.ext
  simp [finProdFinEquiv, Nat.add_comm]

/-! ## The bytes of a message -/

/-- Bit `j` of byte `p` of a bit string's bytes is its bit `8 p + j`. -/
theorem bytesOfBits_bit {n : ℕ} (b : Bits n) {p : ℕ} (hp : p < (bytesOfBits b).size) {j : ℕ} (hj : j < 8) :
    (bytesOfBits b)[p].toBitVec.getLsbD j = if h : p * 8 + j < n then b ⟨_, h⟩ else false := by
  rw [ByteArray.getElem_eq_getElem_data]
  simp only [bytesOfBits, Array.getElem_ofFn, UInt8.toBitVec_ofBitVec]
  rw [BitVec.getLsbD_cast, BitVec.getLsbD_ofBoolListLE]
  simp only [List.getD, List.getElem?_ofFn, hj, ↓reduceDIte, Option.getD]

theorem toBytes_eq {msg : Message} {B : ByteArray} (h : toBytes msg = some B) :
    msg.length % 8 = 0 ∧ B = bytesOfBits (n := msg.length) fun i => msg[i] := by
  unfold toBytes at h
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hwhole
  exact ⟨hwhole, (Option.some.inj h).symm⟩

/-- **Sixteen bytes of a message carry the element its bits there carry.** -/
theorem elementOf_bits {msg : Message} {B : ByteArray} (hB : toBytes msg = some B) {i : ℕ}
    (hi : 16 * i + 16 ≤ B.size) :
    elementOf (fun j : Fin 128 => msg.getD (128 * i + j.val) false) =
      GF128.of (f128OfBytes ⟨(B.extract (16 * i) (16 * i + 16)).data.reverse⟩) := by
  obtain ⟨hwhole, rfl⟩ := toBytes_eq hB
  have hsize := bytesOfBits_size (n := msg.length) fun i => msg[i]
  have key : bytesOfBits (fun j : Fin 128 => msg.getD (128 * i + j.val) false) =
      (bytesOfBits (n := msg.length) fun i => msg[i]).extract (16 * i) (16 * i + 16) := by
    apply ByteArray.ext_getElem (by rw [bytesOfBits_size, ByteArray.size_extract]; omega)
    intro p h1 h2
    have hp : p < 16 := by rw [bytesOfBits_size] at h1; omega
    apply UInt8.toBitVec_inj.mp
    apply BitVec.eq_of_getLsbD_eq
    intro j hj
    have hin : (16 * i + p) * 8 + j < msg.length := by omega
    rw [bytesOfBits_bit _ h1 hj, ByteArray.getElem_extract, bytesOfBits_bit _ _ hj, dite_eq_left (by omega), dite_eq_left hin]
    show msg.getD (128 * i + (p * 8 + j)) false = msg[(16 * i + p) * 8 + j]
    rw [show 128 * i + (p * 8 + j) = (16 * i + p) * 8 + j by omega, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hin]
    rfl
  unfold elementOf
  rw [key]

end FlockChain
