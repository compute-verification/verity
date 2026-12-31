module

public import Proofs.Constructions.FlockTyped.ZkPre
public import Proofs.Constructions.FlockTyped.ZkSlicesAffine
public import Definitions.Flock.ZK.Table

/-! The masked claims' slices against the core's view: on an aligned slot, a repetition's slices of its two masked
claims at the table with its slot filled from the core's mask slot are those at the slot zero plus Φ(u)
(`slices_masked`), slot word i holding the mask slot's word i (`slotBitAt_word`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-- Entry i of a flat list of B blocks of L entries: block i / L's entry i mod L. -/
theorem getD_flatMap_blocks (L : ℕ) (h : ℕ → ℕ → ℕ) : ∀ (B i : ℕ), i < B * L →
    ((List.range B).flatMap fun o => (List.range L).map (h o)).getD i 0 = h (i / L) (i % L)
  | 0, i, hi => by simp at hi
  | B + 1, i, hi => by
    rw [List.range_succ, List.flatMap_append, List.getD_eq_getElem?_getD, List.getElem?_append]
    have len : ((List.range B).flatMap fun o => (List.range L).map (h o)).length = B * L := by
      simp [List.length_flatMap, List.sum_replicate, Nat.mul_comm]
    rw [Nat.add_mul, one_mul] at hi
    by_cases lt : i < B * L
    · simp only [len, lt, ↓reduceIte, ← List.getD_eq_getElem?_getD]
      exact getD_flatMap_blocks L h B i lt
    · simp only [len, lt, ↓reduceIte]
      have hL : 0 < L := by omega
      have q : i / L = B := Nat.div_eq_of_lt_le (by omega) (by rw [Nat.add_mul, one_mul]; omega)
      simp only [List.flatMap_singleton, List.getElem?_map, List.getElem?_range (show i - B * L < L by omega),
        Option.map_some, Option.getD_some, q]
      congr 1
      rw [Nat.mod_eq_sub_mul_div, q, Nat.mul_comm]

section slot
variable (S : Constraints) (sl : MaskSlot)

theorem words_length : (sl.words S).length = 2 ^ S.blocksLog * (2 ^ sl.log / 128) := by
  simp [MaskSlot.words, List.length_flatMap, List.sum_replicate]

/-- **Slot word i holds bits 128·i to 128·i + 127 of the slot.** -/
theorem slotBitAt_word (al : sl.Aligned S) (bits : ℕ → Bool) (i : ℕ) (hi : i < (sl.words S).length) (v : ℕ)
    (hv : v < 128) : slotBitAt S sl bits ((sl.words S).getD i 0) v = bits (128 * i + v) := by
  obtain ⟨st, log7, inBlock, -⟩ := al
  have k7 : 7 ≤ S.kLog := by
    by_contra h
    have : 2 ^ sl.log ≤ 2 ^ S.kLog := by omega
    have := Nat.pow_le_pow_iff_right (show 1 < 2 by norm_num) |>.mp this
    omega
  rw [words_length] at hi
  set K := 2 ^ (S.kLog - 7) with hK
  set L := 2 ^ sl.log / 128 with hL
  have kK : 2 ^ S.kLog = 128 * K := by
    rw [hK, show (128 : ℕ) = 2 ^ 7 by rfl, ← pow_add, Nat.add_sub_cancel' k7]
  have lL : 2 ^ sl.log = 128 * L := by
    rw [hL, show (128 : ℕ) = 2 ^ 7 by rfl, Nat.mul_div_cancel' (Nat.pow_dvd_pow 2 log7)]
  have get : (sl.words S).getD i 0 = i / L * K + sl.start / 128 + i % L := by
    simp only [MaskSlot.words]
    rw [← hK, ← hL, getD_flatMap_blocks L (fun o j => o * K + sl.start / 128 + j) _ i hi]
  have hL0 : 0 < L := by
    rcases Nat.eq_zero_or_pos L with h | h
    · rw [h] at hi; simp at hi
    · exact h
  have im : i % L < L := Nat.mod_lt _ hL0
  have dm : L * (i / L) + i % L = i := Nat.div_add_mod i L
  have st' : sl.start = 128 * (sl.start / 128) := by omega
  have word : 128 * (i / L * K + sl.start / 128 + i % L) + v = (sl.start + 128 * (i % L) + v) + (i / L) * 2 ^ S.kLog := by
    rw [kK]; ring_nf; omega
  have small : sl.start + 128 * (i % L) + v < 2 ^ S.kLog := by
    have : 128 * (i % L) + v < 2 ^ sl.log := by rw [lL]; omega
    omega
  simp only [slotBitAt, get]
  rw [word, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small, Nat.add_mul_mod_self_right,
    Nat.mod_eq_of_lt small, zero_add]
  congr 1
  rw [lL]
  have : 128 * i = 128 * L * (i / L) + 128 * (i % L) := by rw [mul_assoc, ← mul_add, dm]
  have e2 : i / L * (128 * L) = 128 * L * (i / L) := by ring
  omega

end slot

/-- A sum over a list of positions as a sum over its indices. -/
theorem list_sum_fin {M : Type} [AddCommMonoid M] (l : List ℕ) (g : ℕ → M) :
    (l.map g).sum = ∑ i : Fin l.length, g (l.getD i.val 0) := by
  conv_lhs => rw [← List.ofFn_getElem (xs := l)]
  rw [List.map_ofFn, List.sum_ofFn]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [List.getD_eq_getElem?_getD]

section masked
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem ringSwitch_slices_tail (z : Table S) (cs cs' : Fin S.claims → Claim F F S) (rc : RingSwitchCoins F S)
    (k : Fin S.claims) (h : (cs k).tail = (cs' k).tail) :
    (ringSwitch packing S z cs rc).2.slices k = (ringSwitch packing S z cs' rc).2.slices k := by
  simp only [ringSwitch_eq, h]

omit [Extension F] [DecidableEq F] in
theorem ite_castF (b : ZMod 2) (e : F) :
    (if decide (b = 1) = true then e else 0) = e * FlockSoundness.ZK.Table.castF (F := F) b := by
  by_cases hb : b = 1
  · subst hb; simp
  · have h0 : b = 0 := by fin_cases b <;> first | rfl | exact absurd rfl hb
    subst h0; simp

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- A repetition's ring switch on a table, with the claims of its run on another table: the same slices. -/
theorem frontPhases_slices (r : Fin 2) (z z' : Table S) (k : Fin S.claims) :
    (frontPhases lagrange skip pinned packing S c r z).2.2.2.slices k =
      (ringSwitch packing S z (gather (lincheck lagrange S z' (zerocheck lagrange skip pinned S z'
        (c.rep r).plain.zerocheck).1 (c.rep r).plain.lincheck).1
        ((zerocheck lagrange skip pinned S z' (c.rep r).plain.zerocheck).1.cClaim lagrange) (link S c.points))
        (c.rep r).plain.ringSwitch).2.slices k := by
  unfold frontPhases
  dsimp only
  apply ringSwitch_slices_tail
  unfold gather
  split_ifs
  · unfold Claim.tail
    rw [lincheck_point, lincheck_point, (zerocheck_points lagrange skip pinned S z _).1,
      (zerocheck_points lagrange skip pinned S z' _).1]
  · unfold Claim.tail Evaluations.cClaim
    rw [(zerocheck_points lagrange skip pinned S z _).2, (zerocheck_points lagrange skip pinned S z' _).2]
  · rfl

/-- **The masked claims' slices are the core's ν + Φ(u)**: on an aligned slot, the slices of a repetition's two masked
    claims at the table filled from the core's mask slot are those at the slot zero, plus Σ_x eq(p_k, x)·u[x][v]. -/
theorem slices_masked (r : Fin 2) (k : Fin S.claims) (hk : k.val < 2) (z : Table S) (u : MaskAt S sl) (v : Fin 128)
    (al : sl.Aligned S) :
    (frontPhases lagrange skip pinned packing S c r (filledAt S sl z u)).2.2.2.slices k v =
      slicesAt lagrange skip pinned packing S sl c r z k v +
        ∑ x : Fin (maskWords S sl), eqAt (((c.rep r).maskPoints pinned).getD k.val fun _ => 0)
          ((sl.words S).getD x.val 0) * FlockSoundness.ZK.Table.castF (F := F) (u x v) := by
  rw [frontPhases_slices lagrange skip pinned packing S c r _ (fillSlot sl (fun _ => false) z), filledAt,
    slices_affine packing S sl z _ _ _ k v al]
  simp only [slicesAt]
  rw [frontPhases_slices lagrange skip pinned packing S c r (fillSlot sl (fun _ => false) z)
    (fillSlot sl (fun _ => false) z), list_sum_fin]
  congr 1
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [slotBitAt_word S sl al _ x.val x.isLt v.val v.isLt]
  have hb : maskBits S sl u (128 * x.val + v.val) = decide (u x v = 1) := by
    have h1 : (128 * x.val + v.val) / 128 = x.val := by have := v.isLt; omega
    have h2 : (128 * x.val + v.val) % 128 = v.val := by have := v.isLt; omega
    simp only [maskBits, h1, x.isLt, ↓reduceDIte, h2]
  rw [hb, ite_castF]
  congr 2
  obtain ⟨k, hk'⟩ := k
  simp only at hk
  rcases (by omega : k = 0 ∨ k = 1) with rfl | rfl <;> rfl

end masked

end Constructions.FlockTyped
