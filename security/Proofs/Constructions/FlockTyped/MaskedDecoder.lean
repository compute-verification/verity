module

public import Proofs.Constructions.FlockTyped.DecodeColumns
public import Proofs.Constructions.FlockTyped.OpeningHiddenMisses
public import Proofs.Flock.Claims.GS.ZkRadius

/-! Each repetition reads the witness lanes and its own two extra lanes.
Keep the coefficients padded until the statement's padding constant is applied. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Constructions.Common FlockSoundness FlockSoundness.Model FlockLevel3 Claims.GS

variable (lv : Level) (hd : lv.d ≤ 40) (room : 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d)
local notation "width" => 2 ^ lv.lanes + 2
local notation "code" => Claims.Flock.zkLevelZero execArith execArith_correct
  (width) lv.cols lv.tPad lv.d 0 hd room
local notation "reader" => zkReader execArith execArith_correct (width) lv.cols lv.tPad lv.d 0 hd room
local notation "radius" => Accounting.Level.padRadius (modelLevel lv) lv.tPad

/-- At zero the reader simply splits the coefficients at the padding boundary. -/
noncomputable def decodePaddedRows := gsDecode code rf128 reader (1 - radius)

theorem decodePaddedRows_complexity :
    Claims.DecoderComplexity (decodePaddedRows lv hd room) (gsCounted code rf128 reader (1 - radius) 1)
      (fun os => os.length * (width) * 128) zkPoly := by
  rw [← gsBound_zk]
  exact gsDecode_complexity code rf128 reader _ 1 128 (by norm_num)

private theorem padRate_eq :
    1 - radius = Real.sqrt ((↑(2 ^ lv.cols + lv.tPad : ℕ) : ℝ) / ↑(2 ^ lv.d : ℕ)) + 1 / 200 := by
  rw [Accounting.Level.padRadius, Accounting.Level.padRate, Accounting.eta, Nat.cast_pow, Nat.cast_ofNat]
  change 1 - (1 - Real.sqrt ((↑(2 ^ lv.cols + lv.tPad : ℕ) : ℝ) / 2 ^ lv.d) - 1 / 200) = _
  ring

open Classical in
noncomputable def decodedPads (rep : ℕ) (word : ℕ → List Word) :
    List (Fin (width) → Fin (2 ^ lv.cols + lv.tPad) → GF128) :=
  let w := padRows lv.lanes 2 rep lv.d (laneTable word)
  if fits : lv.d ≤ 40 ∧ 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d then
    let ms := decodePaddedRows lv fits.1 fits.2 (columns w)
    let rs := ms.map fun M ℓ => Claims.Flock.zkCoeffs 0 (M.1 ℓ) (M.2 ℓ)
    (rs.filter fun R => decide (CloseRows execArith lv.d (2 ^ lv.cols + lv.tPad) radius w R)).dedup
  else []

private theorem mem_pads (l : Accounting.Level) (k t rep : ℕ) (w : Oracle GF128)
    (R : Fin (2 ^ k + 2) → Fin (2 ^ l.logCols + t) → GF128) :
    R ∈ padList execArith l t k 2 rep w ↔
      CloseRows execArith l.logLen (2 ^ l.logCols + t) (l.padRadius t) (padRows k 2 rep l.logLen w) R := by
  simp only [padList, Finset.mem_filter, Finset.mem_univ, true_and]

/-- Each candidate passes the original all-lanes agreement test. -/
theorem decodedPads_subset (rep : ℕ) (word : ℕ → List Word) :
    (decodedPads lv rep word).toFinset ⊆
      padList execArith (modelLevel lv) lv.tPad lv.lanes 2 rep (laneTable word) := by
  classical
  intro R mem
  rw [List.mem_toFinset] at mem
  unfold decodedPads at mem
  split at mem
  · rw [List.mem_dedup, List.mem_filter, decide_eq_true_eq] at mem
    exact (mem_pads (modelLevel lv) lv.lanes lv.tPad rep (laneTable word) R).mpr mem.2
  · contradiction

theorem decodedPads_nodup (rep : ℕ) (word : ℕ → List Word) : (decodedPads lv rep word).Nodup := by
  unfold decodedPads
  split
  · exact List.nodup_dedup _
  · exact List.nodup_nil

include hd room in
theorem decodedPads_exact (many : 10000 < 2 ^ lv.d * (2 ^ lv.cols + lv.tPad))
    (rep : ℕ) (word : ℕ → List Word) :
    (decodedPads lv rep word).toFinset =
      padList execArith (modelLevel lv) lv.tPad lv.lanes 2 rep (laneTable word) := by
  classical
  refine Finset.Subset.antisymm (decodedPads_subset lv rep word) ?_
  intro R mem
  have close := (mem_pads (modelLevel lv) lv.lanes lv.tPad rep (laneTable word) R).mp mem
  let M : Claims.Flock.ZkMessage GF128 (width) lv.cols lv.tPad :=
    (fun ℓ => (zkUnpad 0 (R ℓ)).1, fun ℓ => (zkUnpad 0 (R ℓ)).2)
  have back : (fun ℓ => Claims.Flock.zkCoeffs 0 (M.1 ℓ) (M.2 ℓ)) = R :=
    funext fun ℓ => zkCoeffs_zkUnpad 0 (R ℓ)
  rw [List.mem_toFinset]
  unfold decodedPads
  rw [dite_eq_left (show lv.d ≤ 40 ∧ 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d from ⟨hd, room⟩),
    List.mem_dedup, List.mem_filter, decide_eq_true_eq]
  refine ⟨List.mem_map.mpr ⟨M, ?_, back⟩, close⟩
  refine mem_decodeColumns code reader rfl (by omega) many radius (padRate_eq lv)
    (padRows lv.lanes 2 rep lv.d (laneTable word)) M ?_
  rw [Claims.Flock.zkLevelZero_enc]
  unfold Claims.Flock.zkEnc
  simp only [show ∀ ℓ, Claims.Flock.zkCoeffs 0 (M.1 ℓ) (M.2 ℓ) = R ℓ from congrFun back]
  exact close

end Constructions.FlockTyped.Deployed
