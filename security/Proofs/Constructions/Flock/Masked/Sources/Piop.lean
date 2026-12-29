import Proofs.Constructions.Flock.Masked.Sources.Reads
import Proofs.Constructions.Flock.Masked.Sources.Guards

/-!
# The PIOP's values in the source

`srcPiopZ`: before a round with no refusal seen, the source's masked values are the honest zerocheck's and lincheck's
messages plus the honest pads, and its switched vectors are the honest trace's.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- What the source's masked PIOP values are read from: the honest messages of the trace, at Core's coins. -/
theorem piopReadZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    Claims.ZKMal.Masked.PiopRead z (czZk s t z.table c) r ((srcZk s t z c w cell 0).rep r.val).masked
      (padsZ t z cell r.val).h (trZ t w cell) (zcZ s c r) (zwZ s t z c w cell) ((cellRandZk z c cell).1.2.1.2.1 r) :=
  ⟨fun hk => srcZk_masked_pad z c w cell r ((layZ_eq t z).symm ▸ hk), trZ_bits hc z c w cell, rhoF_czZk z c r, rfl⟩

section Sv

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

/-- The source's switched vector of masked claim `2r + k` is the view's `ŝ`, where repetition `r`'s opening check
passes. -/
theorem srcZk_sv_masked {k : ℕ} (hk2 : k < 2)
    (h4 : 2 * r.val + k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nC)
    (hpass : FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r .opening) :
    ((srcZk s t z c w cell 0).rep r.val).sv k =
      Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩ v) := by
  have hrep : ((tabZk z.table t).T (czZk s t z.table c)).rep ⟨2 * r.val + k, h4⟩ = r :=
    Composed.rep_of_lt r (2 * r.val + k) (by omega)
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, hk2, h4]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, hk2, h4]
    have hs : (((tabZk z.table t).T (czZk s t z.table c)).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c))
        (vZk s t z c w cell)).sHat ⟨2 * r.val + k, h4⟩ = some ((vZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩) := by
      have hcl : (sentAt (tabZk z.table t) (czZk s t z.table c)).cl ⟨2 * r.val + k, h4⟩ := by
        show FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0
          (((tabZk z.table t).T (czZk s t z.table c)).rep ⟨2 * r.val + k, h4⟩) .opening
        rw [hrep]
        exact hpass
      exact ite_eq_left hcl
    rw [hs]

/-- The source's switched vector of region claim `k − 2` is the view's, at every coin. -/
theorem srcZk_sv_region {k : ℕ} (hk2 : ¬ k < 2) (hkr : k - 2 < ((tabZk z.table t).T (czZk s t z.table c)).tab.nR) :
    ((srcZk s t z c w cell 0).rep r.val).sv k =
      Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sReg ⟨k - 2, hkr⟩ v) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, hk2, hkr]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, hk2, hkr]
    rfl

include hc

/-- Wherever repetition `r`'s ring-switch body `k` is sent before round `n` with no refusal seen, the source's switched
vector `k` is the honest trace's of claim `k`. -/
theorem srcZ_sv {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) {extras : Array _root_.Flock.Claim}
    (he : t.extraClaims (ptsLZ s c.2) = .ok extras) :
    ∀ k < (_root_.Flock.abcClaims t.m t.c.kLog
        (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell))
        (FlockComplete.Replay.Lc.out t.circuitFold t.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r)) ++ extras).size,
      repAt s r.val + 3 + (t.m - 6) + 3 + (t.circuitFold.kLog - 6) + k ≤ n →
      ((srcZk s t z c w cell 0).rep r.val).sv k =
        FlockComplete.switchVec (trZ t w cell)
          (_root_.Flock.abcClaims t.m t.c.kLog
            (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell))
            (FlockComplete.Replay.Lc.out t.circuitFold t.m (trZ t w cell)
              (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r)) ++ extras)[k]! := by
  intro k hk hkn
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  have hm7 : 7 ≤ t.m := by omega
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hfk : t.circuitFold.kLog = t.c.kLog := rfl
  have hz := bitsZ_z hc z c w cell
  rcases Nat.lt_or_ge k 2 with hk2 | hk2
  · have h4 : 2 * r.val + k < _root_.Flock.Zk.RANK_POINTS := by
      have := r.isLt; simp only [_root_.Flock.Zk.RANK_POINTS]; omega
    have hpass := passesZ_of hc z c hn r .opening (by
      show rankSlotZ s t r.val ≤ n
      unfold rankSlotZ
      omega)
    rw [srcZk_sv_masked c w cell r hk2 h4 hpass]
    obtain ⟨hx6, hpt⟩ := Claims.ZKMal.Masked.abc_point_any (czZk s t z.table c) (rF_czZk z c r) (rhoF_czZk z c r)
      (lcReadsZ z c r) (by omega) (trZ t w cell) extras hk2 h4
    exact Claims.ZKMal.Masked.sv_masked_any (czZk s t z.table c) _ (witZk z.table t w) _ hz hm7 _ _ hx6 hpt
  · obtain ⟨hesz, hpt⟩ := extras_ptZ hc z c he
    set A := _root_.Flock.abcClaims t.m t.c.kLog (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell))
      (FlockComplete.Replay.Lc.out t.circuitFold t.m (trZ t w cell)
        (FlockComplete.Replay.Zc.out t.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r))
    have hA2 : A.size = 2 := rfl
    have hkr : k - 2 < 2 * t.regions.size := by
      rw [Array.size_append, hA2, hesz] at hk; omega
    rw [srcZk_sv_region c w cell r (show ¬ k < 2 by omega) hkr,
      FlockComplete.Replay.get_right (show A.size ≤ k by rw [hA2]; omega), hA2]
    obtain ⟨hx6, hpt'⟩ := hpt (k - 2) hkr
    exact Claims.ZKMal.Masked.sv_region_any (czZk s t z.table c) _ (witZk z.table t w) _ hz hm7 ⟨k - 2, hkr⟩ _ hx6 hpt'

end Sv

/-- Before a round with no refusal seen, the source holds the honest PIOP's values at Core's coins from repetition `r`'s
first round on. -/
theorem srcPiopZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) :
    14 ≤ (stZ t).m ∧
      FlockComplete.PiopSrc (liveCoin s c.2) n (stZ t) (layZ t z) (padsZ t z cell r.val).h (trZ t w cell)
        ((srcZk s t z c w cell 0).rep r.val) extras (repAt s r.val) := by
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  have R := piopReadZ hc z c w cell r
  have hr := rF_czZk z c r
  have hl := lcReadsZ z c r
  have hsv := srcZ_sv hc (z := z) c w cell r hn (extras := extras)
  rw [layZ_eq]
  rw [stZ_setup] at he ⊢
  exact ⟨by show 14 ≤ t.m; omega,
    { r1ab := fun _ hi => R.r1ab hr hi
      r1c := fun _ hi => R.r1c hr hi
      ml0 := fun _ hi => R.ml hr hi Nat.zero_lt_two
      ml1 := fun _ hi => R.ml hr hi Nat.one_lt_two
      fa := R.fa
      fb := R.fb
      fc := R.fc hr
      lc := fun _ hfold _ hi => ⟨R.lc hl hfold hi Nat.zero_lt_two, R.lc hl hfold hi Nat.one_lt_two⟩
      zp := fun _ hi => R.zp hl hi
      sv := hsv he }⟩

end FlockArgument.Masked
