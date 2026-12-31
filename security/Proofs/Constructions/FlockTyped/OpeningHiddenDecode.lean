module

public import Proofs.Constructions.FlockTyped.OpeningHiddenQueries
public import Proofs.Constructions.FlockTyped.OpeningLanesFold
public import Proofs.Flock.Soundness.LigeritoPadDecode
import Proofs.Flock.Soundness.NovelBasis
import Proofs.Constructions.FlockTyped.OpeningPieces

/-! The deployed verifier's padded first fold in the coordinates used
by the Reed–Solomon decoding theorem. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity FlockSoundness FlockSoundness.Model Finset
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf fOf_add)

/-- The padding's contribution, for any coefficients of the right length. -/
theorem padAt_toK (cols d : ℕ) (hc : cols + 1 < 64) (hd : cols + 1 ≤ d)
    (padding : F128) (ys : List (Wide F128)) (hy : ys.length ≤ 2 ^ cols) (p : ℕ) :
    toK (padAt omega (0 : Wide F128) padding cols ys p) =
      padCorr execArith d cols ys.length (fOf padding) (fun i => toK ys[i]) p := by
  have basis (j : ℕ) (hj : j < 2 ^ cols) :
      fOf (padBasis omega cols p j) = execArith.Xhat j cols (execArith.omega p) := by
    unfold padBasis xhat
    rw [whats_svTable omega p (cols + 1) (cols + 1) (cols + 1 + 1) le_rfl (by omega)]
    exact (fOf_xhat (cols + 1) p j hc).trans (Xhat_succ_low execArith cols j hj _)
  have factor : fOf (padFactor omega padding cols p) =
      fOf padding + execArith.What cols (execArith.omega p) := by
    unfold padFactor
    rw [fOf_add, ← whats_get cols p (cols + 1) cols (by omega),
      FlockSoundness.Refine.whats_get (cols + 1) p (cols + 1) cols le_rfl (by omega)]
    rfl
  have eq : padAt omega (0 : Wide F128) padding cols ys p =
      (∑ j ∈ range ys.length, ys.getD j 0 * padBasis omega cols p j) * padFactor omega padding cols p := by
    rw [← zipIdx_sum 0 ys (fun v j => v * padBasis omega cols p j)]
    rfl
  rw [eq, toK_smul, factor, map_sum]
  erw [Finset.sum_mul,
    ← Fin.sum_univ_eq_sum_range (fun j => toK (ys.getD j 0 * padBasis omega cols p j) *
      FlockLevel3.embed (fOf padding + execArith.What cols (execArith.omega p)))]
  unfold padCorr
  refine sum_congr rfl fun i _ => ?_
  have hi : i.val < 2 ^ cols := i.isLt.trans_le hy
  have top : 2 ^ cols + i.val < 2 ^ (cols + 1) := by rw [pow_succ]; omega
  obtain ⟨a, rfl⟩ := Nat.exists_eq_add_of_le hd
  rw [toK_smul, basis _ hi, List.getD_eq_getElem _ _ i.isLt,
    Xhat_lift execArith _ _ top, Xhat_lift execArith i.val (cols + 1) (by omega),
    Xhat_succ_low execArith _ _ hi, Xhat_succ_high execArith _ _ hi]
  change _ = _ * FlockLevel3.embed _
  erw [mul_assoc, ← map_mul]
  congr 2
  ring

/-- The same padded column at every correctly sized position, including
the two extra lanes selected by this repetition. -/
theorem hiddenFold_toK (lv : Level) (hc : lv.cols + 1 < 64) (hd : lv.cols + 1 ≤ lv.d)
    (padding : F128) (ys : List (Wide F128)) (hy : ys.length ≤ 2 ^ lv.cols)
    (rep : ℕ) (pair : Wide F128 × Wide F128) (coins : List (Wide F128)) (hk : coins.length = lv.lanes)
    (word : ℕ → List Word) (p : ℕ) (width : (word p).length = 2 ^ lv.lanes + extraLanes) :
    toK (hiddenFold packing omega padding lv rep pair ys coins word p) =
      padColumn execArith lv.d lv.cols ys.length (fOf padding) (coins.map toK)
        ![toK pair.1, toK pair.2] (extraLane lv.lanes 2 rep) (fun i => toK ys[i]) (laneTable word) p := by
  have cut : ((word p).take (2 ^ lv.lanes)).length = 2 ^ coins.length := by simp [hk, width]
  have fold : toK (rowFold packing coins ((word p).take (2 ^ lv.lanes))) =
      foldColumn execArith (coins.map toK) (fun i => laneTable word i p) := by
    rw [rowFold_toK _ _ cut]
    unfold foldColumn
    refine sum_congr rfl fun j hj => ?_
    have hj' : j < 2 ^ lv.lanes := by simpa [hk] using hj
    simp only [laneTable, List.getElem?_take, hj', ↓reduceIte]
  unfold hiddenFold blindAt padColumn
  rw [map_add, fold, map_add, map_add, toK_smul, toK_smul, padAt_toK _ lv.d hc hd _ _ hy,
    Fin.sum_univ_two, ← add_assoc]
  simp only [extraLane, laneTable, List.getD_eq_getElem?_getD, Nat.add_assoc]
  rfl

/-- Outside the two correlated-agreement exceptions, every table near
the verifier's corrected rows is the fold of a candidate fixed by the
committed rows. The candidate list does not depend on the challenges or
on the padding coefficients, only on their prescribed length. -/
theorem hidden_decode (lv : Level) (hd : lv.d ≤ 40) (cols : lv.cols + 1 ≤ lv.d)
    (padding : F128) (ys : List (Wide F128)) (ht : ys.length = lv.tPad) (hy : lv.tPad ≤ 2 ^ lv.cols)
    (rep : ℕ) (pair : Wide F128 × Wide F128) (coins : List (Wide F128)) (hk : coins.length = lv.lanes)
    (word : ℕ → List Word) (radius : ℕ)
    (within : (radius : ℝ) ≤ 2 ^ lv.d * (modelLevel lv).padRadius lv.tPad) :
    let A := execArith
    let l := modelLevel lv
    let code := codePad A execArith_correct l lv.tPad (show lv.d ≤ 64 by omega)
    let δ := l.padRadius lv.tPad
    let C := laneTable word
    let ch := coins.map toK
    let ρ := ![toK pair.1, toK pair.2]
    let rows := rowsK A lv.lanes lv.d C
    MCAGood code δ lv.lanes ch rows →
    ExtrasGood code δ 2 ρ (xrowsK A lv.lanes 2 rep lv.d C) (foldAllRows lv.lanes ch rows) →
    ∀ u : ℕ → F128, hits (List.range (2 ^ lv.d)) (fun p =>
      (word p).length ≠ 2 ^ lv.lanes + extraLanes ∨
      hiddenFold packing omega padding lv rep pair ys coins word p ≠ encodeAt omega lv u p) ≤ radius →
    ∃ M ∈ padList A l lv.tPad lv.lanes 2 rep C,
      ∀ x < 2 ^ lv.cols, toK (unsplit u x) = padFold A (fOf padding) ch ρ M x := by
  classical
  rw [← ht] at hy within ⊢
  intro A l code δ C ch ρ rows good extras u near
  let bad := fun p => (word p).length ≠ 2 ^ lv.lanes + extraLanes ∨
    hiddenFold packing omega padding lv rep pair ys coins word p ≠ encodeAt omega lv u p
  let T := Finset.univ.filter fun q : Fin (2 ^ lv.d) => ¬bad q.val
  have room : 2 ^ lv.cols + ys.length ≤ 2 ^ lv.d := by
    have h := Nat.pow_le_pow_right (n := 2) (by decide) cols
    rw [pow_succ] at h
    omega
  refine decode_pad execArith execArith_correct l ys.length hd (show lv.d ≤ 64 by omega)
    (show lv.cols ≤ lv.d by omega) hy room (fOf padding) lv.lanes 2 rep C ch
    (by simp [ch, hk]) ρ (fun i => toK ys[i]) good extras (fun x => toK (unsplit u x)) T
    (agreement_card lv.d radius δ bad within near) ?_
  intro q hq
  change (⟨q.val, q.isLt⟩ : Fin (2 ^ lv.d)) ∈ T at hq
  simp only [T, bad, Finset.mem_filter, Finset.mem_univ, true_and, not_or, not_not] at hq
  have eq := hiddenFold_toK lv (by omega) cols padding ys hy rep pair coins hk word q.val hq.1
  rw [hq.2, encodeAt_toK lv (by omega)] at eq
  exact eq.symm

end Constructions.FlockTyped.Deployed
