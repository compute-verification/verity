module

public import Proofs.Constructions.FlockTyped.ConversationListSize
public import Proofs.Constructions.FlockTyped.DeployedListSize
public import Proofs.Flock.Claims.GS.Radius

/-! Decode the filled first word by interleaved Reed–Solomon list decoding. A malformed
row can agree after padding. Rechecking the original rows keeps exactly the nearby tables. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model Claims.GS
open _root_.Flock (F128)

noncomputable def columns (lv : Level) (w : ℕ → List Word) :=
  (List.finRange (2 ^ (modelLevel lv).logLen)).map fun q => (q.val, fun ℓ => wordTable lv w ℓ q)

noncomputable def agreement (lv : Level) := 1 - (modelLevel lv).radius

private theorem agreement_eq (lv : Level) :
    agreement lv = Real.sqrt ((↑(2 ^ lv.cols : ℕ) : ℝ) / ↑(2 ^ lv.d : ℕ)) + 1 / 200 := by
  simp only [agreement, Accounting.Level.radius, Accounting.Level.rate, Accounting.eta, modelLevel,
    Level.d, Nat.cast_pow, Nat.cast_ofNat, pow_add, Nat.cast_mul, inv_pow]
  rw [show (2 : ℝ) ^ lv.cols / (2 ^ lv.cols * 2 ^ lv.rate) = (2 ^ lv.rate : ℝ)⁻¹ by field_simp]
  ring

variable (lv : Level) (hc : lv.cols ≤ 40)
local notation "code" => Claims.Flock.levelZero execArith execArith_correct lv.lanes lv.cols hc
local notation "reader" => levelZeroReader execArith execArith_correct lv.lanes lv.cols hc

noncomputable def decodeRows := gsDecode code rf128 reader (agreement lv)

/-- The counted arithmetic of the decoder on any input, measured in column bits.
This excludes constructing the columns and checking the output tables. -/
theorem decodeRows_complexity :
    Claims.DecoderComplexity (decodeRows lv hc) (gsCounted code rf128 reader (agreement lv) 1)
      (fun os => os.length * 2 ^ lv.lanes * 128) flockPoly := by
  rw [← gsBound_flock]
  exact gsDecode_complexity code rf128 reader _ 1 128 (by norm_num)

theorem mem_decodeRows (len : lv.d ≤ 64) (many : 10000 < 2 ^ lv.d * 2 ^ lv.cols)
    (rad : ℕ) (within : (rad : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).radius)
    (w : ℕ → List Word) (g : ℕ → F128) (near : Near packing omega lv rad w g) :
    msgOf lv g ∈ decodeRows lv hc (columns lv w) := by
  classical
  refine mem_gsDecode code rf128 reader ?_ _ ?_ ?_ _ ?_
  · rw [agreement_eq]; positivity
  · apply Claims.Flock.levelZero_points_nodup
    · rw [columns, List.map_map]
      exact (List.nodup_finRange _).map Fin.val_injective
    · intro p hp
      obtain ⟨q, _, rfl⟩ := List.mem_map.mp hp
      exact lt_of_lt_of_le q.isLt (Nat.pow_le_pow_right (by norm_num) len)
  · rw [columns, List.length_map, List.length_finRange, agreement_eq]
    exact johnsonCount_le_len (Nat.two_pow_pos _) many
  · unfold Claims.IRS.agreeCount
    rw [Claims.Flock.levelZero_enc, columns, List.length_map, List.length_finRange,
      List.filter_map, List.length_map]
    let P := fun q : Fin (2 ^ (modelLevel lv).logLen) =>
      Claims.Flock.levelZeroEnc execArith lv.lanes lv.cols (msgOf lv g) q.val =
        fun ℓ => wordTable lv w ℓ q
    change agreement lv * ↑(2 ^ lv.d : ℕ) ≤ ↑(((List.finRange _).filter fun q => decide (P q)).length)
    rw [length_filter_finRange P, Nat.cast_pow, Nat.cast_ofNat]
    apply le_trans (close_of_near lv (by omega) rad within w g near)
    apply Nat.cast_le.mpr
    apply Finset.card_le_card
    intro q hq
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hq ⊢
    exact funext fun ℓ => (hq ℓ).symm


private theorem unpack_msg (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (z : Constructions.FlockTyped.Table S) :
    unpackTable packing S (tableOf (msgOf (levelOf S.m 0)
      (packed packing.pack (⟨z, []⟩ : Witness S)))) = z := by
  let g := packed packing.pack (⟨z, []⟩ : Witness S)
  let l := levelOf S.m 0
  have shape : l.cols + l.lanes = S.m - 7 := by
    have hs := schedule_shape S.m h1 h2
    have l0 : l = levelAt S.m 0 := schedule_getD _ 0 (by omega)
    rw [l0]; simp only [levelAt, ↓reduceIte]; omega
  have inverse : msgOf l (tableOf (msgOf l g)) = msgOf l g := by
    funext ℓ c
    change Refine.fOf (tableOf (msgOf l g) (c.val * 2 ^ l.lanes + ℓ.val)) = _
    rw [Nat.add_comm, Nat.mul_comm c.val, tableOf, flat_add_mul]
    exact read.apply_symm_apply _
  by_contra ne
  obtain ⟨i, hi, diff⟩ := packed_ne packing S packing_facts _ _ ne
  rw [packed_unpackTable packing S (by omega) packing_facts.pack_bit _ i hi] at diff
  exact diff (msgOf_eq l _ _ inverse i (by rw [shape]; exact hi))

private theorem firstFits (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    let l := levelOf S.m 0
    l.cols ≤ 40 ∧ l.d ≤ 64 ∧ 10000 < 2 ^ l.d * 2 ^ l.cols := by
  have all : ∀ m < 36, 22 ≤ m → let l := levelOf m 0
    l.cols ≤ 40 ∧ l.d ≤ 64 ∧ 10000 < 2 ^ l.d * 2 ^ l.cols := by decide
  exact all S.m (by omega) h1

open Classical in
/-- Decode, restore the bits and check the distance on the original rows. -/
noncomputable def decodeTables (S : Constraints) (w : ℕ → List Word) :
    List (Constructions.FlockTyped.Table S) :=
  let l := levelOf S.m 0
  if fits : l.cols ≤ 40 then
    let candidates := (decodeRows l fits (columns l w)).map fun M => unpackTable packing S (tableOf M)
    (candidates.filter fun z =>
      decide (hits (List.range (2 ^ l.d)) (fun q => w q ≠ codeword packing omega S z q) ≤ radAt S 0)).dedup
  else []

/-- Exact membership, including for words with missing or excess lanes. -/
theorem mem_decodeTables (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35)
    (w : ℕ → List Word) (z : Constructions.FlockTyped.Table S) :
    z ∈ decodeTables S w ↔
      hits (List.range (2 ^ (levelOf S.m 0).d)) (fun q => w q ≠ codeword packing omega S z q) ≤ radAt S 0 := by
  classical
  obtain ⟨cols, len, many⟩ := firstFits S h1 h2
  unfold decodeTables
  rw [dite_eq_left cols, List.mem_dedup, List.mem_filter, decide_eq_true_eq]
  refine ⟨And.right, fun near => ⟨?_, near⟩⟩
  exact List.mem_map.mpr ⟨_, mem_decodeRows _ cols len many _ (within_radAt S h1 h2 0 (Nat.zero_le _))
    w (packed packing.pack (⟨z, []⟩ : Witness S)) near, unpack_msg S h1 h2 z⟩

theorem decodeTables_complete (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    ListComplete packing omega S (radAt S 0) (decodeTables S) :=
  fun w z => (mem_decodeTables S h1 h2 w z).mpr

theorem decodeTables_length (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (w : ℕ → List Word) :
    (decodeTables S w).length ≤ listAt S 0 := by
  refine size_of_listSize packing omega S h1 h2 packing_facts _ _ (listSize S h1 h2) w _ ?_
    fun z mem => (mem_decodeTables S h1 h2 w z).mp mem
  unfold decodeTables
  rw [dite_eq_left (firstFits S h1 h2).1]
  exact List.nodup_dedup _

end Constructions.FlockTyped.Deployed
