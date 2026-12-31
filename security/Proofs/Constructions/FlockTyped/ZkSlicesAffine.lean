module

public import Proofs.Constructions.FlockTyped.ZkTable
public import Proofs.Constructions.FlockTyped.Algebra.Sums
public import Mathlib.Algebra.BigOperators.Intervals

/-! Link 3: the ring switch's slices are affine in the slot's bits. A slice is a sum over packed words; filling the slot
changes only the words of the slot, and on an aligned slot those are the slot's words (`MaskSlot.words`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-- A sum over the cube's words with a term only at the slot's words is the sum over the slot's words: on an aligned
    slot, bit v of word y lies in the slot exactly when y is one of `MaskSlot.words`. -/
theorem sum_slotWords {M : Type} [AddCommMonoid M] (S : Constraints) (sl : MaskSlot) (al : sl.Aligned S)
    (v : Fin 128) (g : ℕ → M) :
    ∑ y : Fin (2 ^ (S.m - 7)), (if sl.has ((128 * y.val + v.val) % 2 ^ S.kLog) then g y.val else 0) =
      ((sl.words S).map g).sum := by
  obtain ⟨st, log7, inBlock, -⟩ := al
  have k7 : 7 ≤ S.kLog := by
    by_contra h
    have : 2 ^ sl.log ≤ 2 ^ S.kLog := by omega
    have := Nat.pow_le_pow_iff_right (show 1 < 2 by norm_num) |>.mp this
    omega
  set K := 2 ^ (S.kLog - 7) with hK
  set L := 2 ^ sl.log / 128 with hL
  have kK : 2 ^ S.kLog = 128 * K := by
    rw [hK, show (128 : ℕ) = 2 ^ 7 by rfl, ← pow_add, Nat.add_sub_cancel' k7]
  have lL : 2 ^ sl.log = 128 * L := by
    rw [hL, show (128 : ℕ) = 2 ^ 7 by rfl, Nat.mul_div_cancel' (Nat.pow_dvd_pow 2 log7)]
  have sL : sl.start / 128 + L ≤ K := by omega
  have N : 2 ^ (S.m - 7) = 2 ^ S.blocksLog * K := by
    rw [hK, ← pow_add]; unfold Constraints.m; congr 1; omega
  rw [Fin.sum_univ_eq_sum_range (fun y => if sl.has ((128 * y + v.val) % 2 ^ S.kLog) then g y else 0), N,
    sum_range_mul]
  simp only [MaskSlot.words, List.flatMap, List.map_flatten, List.sum_flatten, List.map_map]
  rw [← hK, ← hL]
  simp only [Function.comp_def, range_sum]
  refine Finset.sum_congr rfl fun o _ => ?_
  have inner : ∀ w ∈ range K, (if sl.has ((128 * (o * K + w) + v.val) % 2 ^ S.kLog) then g (o * K + w) else 0) =
      if w ∈ Ico (sl.start / 128) (sl.start / 128 + L) then g (o * K + w) else 0 := by
    intro w hw
    have hw := Finset.mem_range.mp hw
    have mod : (128 * (o * K + w) + v.val) % 2 ^ S.kLog = 128 * w + v.val := by
      rw [kK, show 128 * (o * K + w) + v.val = 128 * w + v.val + (128 * K) * o by ring, Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt (by omega)]
    have hv := v.isLt
    rw [mod]
    congr 1
    simp only [MaskSlot.has, Finset.mem_Ico, Bool.and_eq_true, decide_eq_true_eq, eq_iff_iff]
    omega
  rw [Finset.sum_congr rfl inner, ← Finset.sum_filter,
    show (range K).filter (· ∈ Ico (sl.start / 128) (sl.start / 128 + L)) = Ico (sl.start / 128) (sl.start / 128 + L) by
      ext w; simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]; omega,
    Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel_left]
  rw [List.map_map, range_sum]
  exact Finset.sum_congr rfl fun j _ => by simp only [Function.comp_apply, add_assoc]

variable {F : Type} [Field F]

/-- One word's term of a slice: the table filled from `bits` is the table filled with zeros, plus the slot's bit
    where the word's bit v lies in the slot. -/
theorem fill_term (S : Constraints) (sl : MaskSlot) (bits : ℕ → Bool) (z : Table S) (e : F) (y v : ℕ)
    (h : 128 * y + v < 2 ^ S.m) :
    (if bit (fillSlot sl bits z) (128 * y + v) then e else 0) =
      (if bit (fillSlot sl (fun _ => false) z) (128 * y + v) then e else 0) +
        if sl.has ((128 * y + v) % 2 ^ S.kLog) then (if slotBitAt S sl bits y v then e else 0) else 0 := by
  have lt : (128 * y + v) / 2 ^ S.kLog < 2 ^ S.blocksLog := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← pow_add]; unfold Constraints.m at h; omega
  have sb : slotBitAt S sl bits y v =
      bits ((128 * y + v) / 2 ^ S.kLog * 2 ^ sl.log + ((128 * y + v) % 2 ^ S.kLog - sl.start)) := rfl
  simp only [bit, lt, ↓reduceDIte, fillSlot, sb]
  split <;> simp

theorem slices_affine [CharP F 2] [Extension F] [DecidableEq F] (packing : Packing F) : SlicesAffine packing := by
  intro S sl z bits cs c k v al
  have hv := v.isLt
  have term : ∀ y : Fin (2 ^ (S.m - 7)), 128 * y.val + v.val < 2 ^ S.m := by
    intro y
    have hy := y.isLt
    rcases Nat.lt_or_ge S.m 7 with h | h
    · have m6 : S.m = 6 := by have := S.six; unfold Constraints.m at h ⊢; omega
      exfalso; obtain ⟨-, l7, ib, -⟩ := al
      have : 2 ^ 7 ≤ 2 ^ S.kLog := le_trans (Nat.pow_le_pow_right (by norm_num) l7) (by omega)
      have := Nat.pow_le_pow_iff_right (show 1 < 2 by norm_num) |>.mp this
      unfold Constraints.m at m6; omega
    · have : 2 ^ S.m = 128 * 2 ^ (S.m - 7) := by
        rw [show (128 : ℕ) = 2 ^ 7 by rfl, ← pow_add, Nat.add_sub_cancel' h]
      omega
  simp only [ringSwitch_eq]
  rw [finRange_foldl_ite, finRange_foldl_ite, zero_add, zero_add,
    ← sum_slotWords S sl al v fun x => if slotBitAt S sl bits x v.val then eqAt (cs k).tail x else 0,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun y _ => ?_
  have e := fill_term S sl bits z (eqAt (cs k).tail y.val) y.val v.val (term y)
  simpa only [ite_eq_right_iff] using e

end Constructions.FlockTyped
