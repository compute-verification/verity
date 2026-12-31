module

public import Proofs.Constructions.FlockTyped.ZkTable
public import Proofs.Constructions.FlockTyped.LinkPhase

/-! Link 4: the link claims' slices are public. A link claim's tail puts 0 or 1 on the region's fixed bits from bit 7
on, so its eq weight is zero at every packed word off the region; on a region of whole words a word at the region lies
in it whole, and there the filled table, the satisfying table and the public table all hold the region's bits. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

/-- A table holds the public table's bit at every region position. -/
def RegionsPublic (S : Constraints) (z : Table S) : Prop :=
  ∀ R ∈ S.regions, ∀ (o : Fin (2 ^ S.blocksLog)) (c : Fin (2 ^ S.kLog)) (i : Fin (2 ^ R.free.length)), R.At c i →
    publicTable S o c = z o c

theorem regionsPublic_publicTable (S : Constraints) : RegionsPublic S (publicTable S) := fun _ _ _ _ _ _ => rfl

/-- At a satisfying table, the public table is the table at every region position. -/
theorem publicTable_at (S : Constraints) (z : Table S) (hz : Satisfies S z) {R : Region S.kLog S.blocksLog}
    (mem : R ∈ S.regions) (o : Fin (2 ^ S.blocksLog)) {c : Fin (2 ^ S.kLog)} {i : Fin (2 ^ R.free.length)}
    (at_ : R.At c i) : publicTable S o c = z o c := by
  have allAt : ∀ (R' : Region S.kLog S.blocksLog) (i' : Fin (2 ^ R'.free.length)),
      ((List.finRange S.kLog).all fun j => c.val.testBit j.val == R'.bitAt i'.val j) = true ↔ R'.At c i' := by
    intro R' i'
    simp only [List.all_eq_true, List.mem_finRange, beq_iff_eq, true_implies, Region.At]
  refine Bool.eq_iff_iff.mpr ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨R', mem', h⟩ := List.any_eq_true.mp h
    obtain ⟨i', -, h⟩ := List.any_eq_true.mp h
    rw [Bool.and_eq_true, allAt] at h
    rw [hz.2.2 R' mem' o c i' h.1]
    exact h.2
  · refine List.any_eq_true.mpr ⟨R, mem, List.any_eq_true.mpr ⟨i, List.mem_finRange _, ?_⟩⟩
    rw [Bool.and_eq_true, allAt, ← hz.2.2 R mem o c i at_]
    exact ⟨at_, h⟩

variable {F : Type} [Field F]

/-- Off a whole-word region's positions, the eq weight of its claim's tail at the packed word is zero: some fixed bit
    from bit 7 on differs, and the tail's coordinate there is that bit's 0 or 1. -/
theorem regionTail_off [CharP F 2] (S : Constraints) (R : Region S.kLog S.blocksLog) (whole : R.WholeWord)
    (r : Fin (24 + S.blocksLog) → F) (y v : ℕ) (hv : v < 128) (j : Fin S.kLog) (hj : j ∉ R.free)
    (ne : ((128 * y + v) % 2 ^ S.kLog).testBit j.val ≠ R.fixed.testBit j.val) :
    eqAt (regionClaim S R r).tail y = 0 := by
  have two : (1 : F) + 1 = 0 := by rw [← two_mul, mul_one]; exact CharP.cast_eq_zero F 2
  have j7 : 7 ≤ j.val := by
    by_contra h
    exact hj (whole j (by omega))
  have jm : j.val - 7 < S.m - 7 := by have := j.isLt; unfold Constraints.m; omega
  have bitY : y.testBit (j.val - 7) = ((128 * y + v) % 2 ^ S.kLog).testBit j.val := by
    rw [Nat.testBit_mod_two_pow, decide_eq_true j.isLt, Bool.true_and]
    have d := Nat.testBit_div_two_pow (n := 7) (128 * y + v) (j.val - 7)
    rwa [show (128 * y + v) / 2 ^ 7 = y by omega, Nat.sub_add_cancel j7] at d
  have coord : (regionClaim S R r).tail ⟨j.val - 7, jm⟩ = if R.fixed.testBit j.val then 1 else 0 := by
    simp only [regionClaim, Claim.tail, regionPoint]
    simp only [show 6 + (j.val - 7 + 1) < S.kLog by have := j.isLt; omega, ↓reduceDIte]
    have e : (⟨6 + (j.val - 7 + 1), by have := j.isLt; omega⟩ : Fin S.kLog) = j := Fin.ext (by simp only; omega)
    simp only [e, hj, ↓reduceDIte]
    simp only [show 6 + (j.val - 7 + 1) = j.val by omega]
  rw [eqAt_prod]
  refine Finset.prod_eq_zero (Finset.mem_univ ⟨j.val - 7, jm⟩) ?_
  rw [coord, bitY]
  cases e : ((128 * y + v) % 2 ^ S.kLog).testBit j.val <;> cases f : R.fixed.testBit j.val <;> simp_all

theorem Satisfies.regionsPublic {S : Constraints} {z : Table S} (hz : Satisfies S z) : RegionsPublic S z :=
  fun _ mem o _ _ at_ => publicTable_at S z hz mem o at_

/-- **The link claims' slices are public** at every table holding the public bits at the region positions, on regions
    of whole words that do not read the slot, filled from any bits. -/
theorem link_slices_at [CharP F 2] [Extension F] [DecidableEq F] (packing : Packing F) (S : Constraints)
    (sl : MaskSlot) (z : Table S) (bits bits' : ℕ → Bool) (points : LinkPoints F S) (ab cc : Claim F F S)
    (c : RingSwitchCoins F S) (i : Fin (2 * S.regions.length)) (v : Fin 128) (whole : S.WholeWords)
    (unread : sl.Unread S) (hreg : RegionsPublic S z) :
    (ringSwitch packing S (fillSlot sl bits z) (gather ab cc (link S points)) c).2.slices (linkClaim S i) v =
      (ringSwitch packing S (fillSlot sl bits' (publicTable S)) (gather ab cc (link S points)) c).2.slices
        (linkClaim S i) v := by
  have mem : S.regions.get ⟨i.val / 2, by omega⟩ ∈ S.regions := List.get_mem _ _
  have claim : gather ab cc (link S points) (linkClaim S i) =
      regionClaim S (S.regions.get ⟨i.val / 2, by omega⟩) (points ⟨i.val % 2, by omega⟩) := by
    simp only [gather, linkClaim, link, show ¬(i.val + 2 < 2) by omega, ↓reduceDIte, Nat.add_sub_cancel]
  simp only [ringSwitch_eq]
  rw [claim]
  generalize S.regions.get ⟨i.val / 2, by omega⟩ = R at mem ⊢
  generalize points ⟨i.val % 2, by omega⟩ = r
  refine congrArg (fun f => (List.finRange (2 ^ (S.m - 7))).foldl f 0) (funext fun acc => funext fun y => ?_)
  have hv := v.isLt
  by_cases lt : (128 * y.val + v.val) / 2 ^ S.kLog < 2 ^ S.blocksLog
  swap
  · simp only [bit, lt, ↓reduceDIte]
  let c' : Fin (2 ^ S.kLog) := ⟨(128 * y.val + v.val) % 2 ^ S.kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  by_cases agree : ∀ j : Fin S.kLog, j ∉ R.free → c'.val.testBit j.val = R.fixed.testBit j.val
  · have at_ : R.At c' (R.index c') := by
      have := R.pos_at (R.index c')
      rwa [R.pos_index c' agree] at this
    have off : sl.has c'.val = false := unread.2.2.2 R mem c' _ at_
    have pub := hreg R mem ⟨_, lt⟩ _ _ at_
    simp only [bit, lt, ↓reduceDIte, fillSlot]
    simp only [c'] at off pub
    rw [off, pub]
    rfl
  · push Not at agree
    obtain ⟨j, hj, ne⟩ := agree
    rw [regionTail_off S R (whole R mem) r y.val v.val hv j hj ne]
    split <;> split <;> simp

theorem link_slices_public [CharP F 2] [Extension F] [DecidableEq F] (packing : Packing F) :
    LinkSlicesPublic packing :=
  fun S sl z bits bits' points ab cc c i v whole unread hz =>
    link_slices_at packing S sl z bits bits' points ab cc c i v whole unread hz.regionsPublic

end Constructions.FlockTyped
