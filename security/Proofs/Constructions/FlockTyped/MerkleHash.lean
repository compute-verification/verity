module

public import constructions.Common.WordBits
public import Proofs.Constructions.Hm96
public import Proofs.Constructions.Hm96Parameters
public import Proofs.Flock.Soundness.Discharge.Hm.Mask
public import Proofs.Flock.Soundness.Discharge.Hm.Salt
import all Init.Data.String.Defs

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

open Verity.Circuit
open Shape (axis)
open Flock.Hm96.Default512 (saltPrefix leafPrefix)

theorem hash_words (n : Nat) (x : ByteArray) (h : x.size = 8*n) :
    run (hash parameters.k parameters.iv n) (big x) = big (n := 8) (Flock.Sha512.hash x) := by
  funext i
  unfold big
  rw [← Sha512.hash_eq x h,digest_word]
  rfl

def xorBytes (x m : ByteArray) : ByteArray :=
  ⟨(Array.range 64).map fun i => x.get! i ^^^ m.get! i⟩

theorem xor_words (x m : ByteArray) :
    run (each 8 Word64.xor) (Sum.elim (big x) (big m)) = big (n := 8) (xorBytes x m) := by
  have eq : run (each 8 Word64.xor) (Sum.elim (big x) (big m)) =
      fun i : Fin 8 => big x i ^^^ big m i := by
    funext i
    rw [run_each]
    rfl
  rw [eq]
  apply messageBit_ext
  intro i hi
  rw [messageBit_big _ _ _ hi]
  have h : i/8 < 64 := by omega
  have e : (xorBytes x m).get! (i/8) = x.get! (i/8) ^^^ m.get! (i/8) := by
    rw [Flock.Sha512.get!_eq,getElem!_pos _ _ (by simpa [xorBytes] using h)]
    simp [xorBytes]
  rw [bitL,← get!_eq_getD,e,UInt8.toNat_xor,Nat.testBit_xor,get!_eq_getD,get!_eq_getD]
  change _ = (bitL x.data.toList i ^^ bitL m.data.toList i)
  rw [← messageBit_big 8 x i hi, ← messageBit_big 8 m i hi]
  simp only [messageBit,dite_eq_left (show i/64 < 8 by omega),UInt64.toNat_xor,Nat.testBit_xor]

theorem tag_words (s : ByteArray) (h : saltPrefix.size = 128) :
    Program.feed (Wiring.reshape (Block.sum Salt) (axis 40) (by decide)) (Sum.elim parameters.saltPrefix (big s)) =
      big (n := 40) (saltPrefix ++ s) := by
  have e := flatten_record (Block.sum Salt) 40 (by decide) (saltPrefix ++ s)
  rw [record_append Block Salt _ _ h] at e
  exact e

theorem data_words (x y : ByteArray) (hx : x.size = 64) (h : leafPrefix.size = 128) :
    Program.feed (Wiring.reshape (Block.sum (Digest.sum Digest)) (axis 32) (by decide))
      (Sum.elim parameters.leafPrefix (Sum.elim (big x) (big y))) = big (n := 32) (leafPrefix ++ (x ++ y)) := by
  have e := flatten_record (Block.sum (Digest.sum Digest)) 32 (by decide) (leafPrefix ++ (x ++ y))
  rw [record_append Block _ _ _ h,record_append Digest Digest x y hx] at e
  exact e

theorem leafWith_words {n : Nat} (first : Code (axis n) Digest) (row : Fin n → UInt64)
    (x s : ByteArray) (hx : run first row = big (n := 8) (Flock.Sha512.hash x)) (hs : s.size = 192) :
    run (leafWith parameters first) (Sum.elim row (big s)) =
      big (n := 8) (Flock.Hm96.Default512.leaf (Flock.Sha512.hash x) s) := by
  have salt := size_saltPrefix
  have tag : leafPrefix.size = 128 := by
    rw [Flock.Hm96.Default512.leafPrefix, Flock.Hm96.leafPrefix, Flock.Hm96.pad, ByteArray.size_append,
      ByteArray.size_append, show Flock.Hm96.sha512.hash = Flock.Sha512.hash from rfl,
      show (Flock.Sha512.hash Flock.Hm96.Default512.key).size = 64 from Array.size_ofFn,
      show Flock.Hm96.sha512.leafTag.size = 27 by decide +kernel]
    rfl
  rw [leafWith_run]
  dsimp only
  let b := xorBytes (Flock.Sha512.hash x) (Flock.Hm96.Default512.mask s)
  let c := Flock.Sha512.hash (saltPrefix ++ s)
  have hb : b.size = 64 := by simp [b,xorBytes,ByteArray.size]
  have hc : c.size = 64 := by exact Array.size_ofFn
  rw [hx,mask_words,xor_words,tag_words s salt,hash_words 40 _ (by simp [salt,hs]),
    data_words b c hb tag,hash_words 32 _ (by simp [tag,hb,hc])]
  rfl

/-- The HM96 leaf program agrees with the deployed hash for every whole-word
row and every 192-byte salt. -/
theorem leaf_words (n : Nat) (x s : ByteArray) (hx : x.size = 8*n) (hs : s.size = 192) :
    run (leaf parameters n) (Sum.elim (big x) (big s)) =
      big (n := 8) (Flock.Hm96.Default512.leaf (Flock.Sha512.hash x) s) := by
  exact leafWith_words _ _ x s (hash_words n x hx) hs

theorem shortLeaf_words (x s : ByteArray) (hx : x.size < 112) (hs : s.size = 192) :
    run (shortLeaf parameters) (Sum.elim (wordsAt (Flock.Sha512.padOnto x x.size) 0) (big s)) =
      big (n := 8) (Flock.Hm96.Default512.leaf (Flock.Sha512.hash x) s) := by
  unfold shortLeaf
  apply leafWith_words _ _ x s _ hs
  funext i
  unfold big
  rw [← short_hash x hx,digest_word]
  simp only [run,Program.run_let,Program.run_ret,Program.inputs_pair,Program.inputs_id,Program.inputs_left,
    Program.inputs_right,Sum.elim_inl,Sum.elim_inr]
  simp only [← run.eq_def,constants_eq]
  rfl

def hashWords {k : Nat} (b : (Fin (64*k) → Bool)) (i : Fin k) : UInt64 :=
  let bits := List.ofFn fun j : Fin 64 =>
    b ⟨64*i.val + reverseIndex j.val, by unfold reverseIndex; omega⟩
  UInt64.ofBitVec ((BitVec.ofBoolListLE bits).cast (by simp [bits]))
open scoped Program

def hashProgram (k : Nat) : Code (axis (64*k)) (axis k) :=
  .ret (.ofFn (O := Shape.prod (axis k) (axis 64)) fun (i,j) =>
    ⟨64*i.val + reverseIndex j.val, by unfold reverseIndex; omega⟩) ≫
  (packBits 64).map k ≫ .ret (.ofFn fun i => (i,0))

theorem hashProgram_eq {k : Nat} (b : Fin (64*k) → Bool) :
    run (hashProgram k) (bit ∘ b) = hashWords b := by
  funext i
  let bits := fun j : Fin 64 => b ⟨64*i.val + reverseIndex j.val, by unfold reverseIndex; omega⟩
  simp only [run,hashProgram,Program.run_seq,Program.run_ret,Program.feed,Function.comp_apply,
    Wiring.get_ofFn]
  erw [Program.run_map (packBits 64) k _ i 0]
  simp only [Function.comp_apply,Wiring.get_ofFn]
  change run (packBits 64) (bit ∘ bits) 0 = _
  rw [packBits_eq]
  apply UInt64.toBitVec_inj.mp
  simp [hashWords, bits, Nat.toUInt64]
  apply BitVec.eq_of_toNat_eq
  have h := (BitVec.ofBoolListLE (List.ofFn bits)).isLt
  simp only [List.length_ofFn] at h
  simp [Nat.mod_eq_of_lt h, bits]


theorem hashWords_eq {k : Nat} (b : (Fin (64*k) → Bool)) (x : Fin k → UInt64)
    (h : ∀ i, b i = messageBit x i.val) : hashWords b = x := by
  funext i
  apply UInt64.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  simp only [hashWords, UInt64.toBitVec_ofBitVec, BitVec.getLsbD_cast,
    BitVec.getLsbD_ofBoolListLE, List.getD, List.getElem?_ofFn, hj, ↓reduceDIte, Option.getD, h]
  have q : (64*i.val + reverseIndex j)/64 = i.val := by unfold reverseIndex; omega
  have r : (64*i.val + reverseIndex j)%64 = reverseIndex j := by unfold reverseIndex; omega
  simp only [messageBit, q, i.isLt, ↓reduceDIte, r,
    show reverseIndex (reverseIndex j) = j by unfold reverseIndex; omega]
  rfl

end Constructions.Common.Hm96
