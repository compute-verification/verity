module

public import Proofs.Constructions.Hm96
public import Proofs.Constructions.Hm96Parameters
public import Proofs.Flock.Soundness.Discharge.Hm.Mask

/-! The two algorithms for the HM96 mask agree at every output bit. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Hm96
open Word64 Sha512 FlockSoundness.Discharge.Hm
open Flock.Sha512 (word)

theorem messageBit_big (n : Nat) (d : ByteArray) (i : Nat) (hi : i < 64*n) :
    messageBit (big (n := n) d) i = bitL d.data.toList i := by
  have q : i/64 < n := by omega
  let j : Fin 8 := ⟨i%64/8,by omega⟩
  have a := word_byte d (8*(i/64)) j
  rw [show 8*(i/64)+j.val=i/8 by dsimp [j]; omega,get!_eq_getD] at a
  unfold messageBit bitL
  rw [dite_eq_left q,← a]
  have h : i%8 < 8 := by omega
  have g : 8*(7-j.val) < 64 := by omega
  simp only [big,byteAt,UInt64.toNat_toUInt8,Nat.testBit_mod_two_pow,h,decide_true,Bool.true_and,
    UInt64.toNat_shiftRight,Nat.testBit_shiftRight]
  have small : (8*(7-j.val)).toUInt64.toNat % 64 = 8*(7-j.val) := by
    rw [Nat.toUInt64_eq, UInt64.toNat_ofNat', Nat.mod_eq_of_lt (show 8*(7-j.val)<2^64 by omega), Nat.mod_eq_of_lt g]
  rw [small,show 8*(7-j.val) + i%8 = reverseIndex (i%64) by unfold reverseIndex; dsimp [j]; omega]

/-- Match the circuit's column sums against the deployed lookup tables. -/
theorem mask_deployed (s : ByteArray) (i : Nat) (hi : i < 512) :
    messageBit (run (mask parameters.key) (big (n := 24) s)) i =
    bitL (Flock.Hm96.Default512.mask s).data.toList i := by
  have eq := bitL_mask s.data.toList hi
  simp only [Array.toArray_toList] at eq
  rw [mask_bit _ _ _ hi,eq]
  unfold parameters
  change xsum (List.range 1536) _ = xsum (List.range 1536) _
  apply xsum_congr
  intro j hj
  have lt := List.mem_range.mp hj
  rw [← messageBit_eq, messageBit_big _ _ _ (by omega),messageBit_big _ _ _ (by omega)]
  change (_ && _) = (kb (i+j) && _)
  rw [kb_eq, get!_eq_getD]
  rfl

theorem messageBit_ext {n : Nat} (x y : Fin n → UInt64)
    (h : ∀ i < 64*n, messageBit x i = messageBit y i) : x = y := by
  suffices run (endian n) x = run (endian n) y by
    rw [← endian_twice x,this,endian_twice]
  funext j
  apply UInt64.toNat_inj.mp
  apply Nat.eq_of_testBit_eq
  intro i
  by_cases hi : i < 64
  · have a := h (64*j.val+i) (by omega)
    rw [messageBit_eq,messageBit_eq,bitAt_add _ _ _ hi,bitAt_add _ _ _ hi] at a
    exact a
  · have bound (v : UInt64) : v.toNat.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le v.toNat_lt (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [bound,bound]

theorem mask_words (s : ByteArray) :
    run (mask parameters.key) (big s) = big (n := 8) (Flock.Hm96.Default512.mask s) := by
  apply messageBit_ext
  intro i hi
  rw [messageBit_big _ _ _ hi,mask_deployed s i hi]

end Constructions.Common.Hm96
