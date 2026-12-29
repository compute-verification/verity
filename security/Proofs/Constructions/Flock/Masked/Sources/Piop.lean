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

section Zc

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

/-- The source masks the clear value `v` at the index `k` with the honest pad. -/
abbrev SrcMasks (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : ℕ) (v : _root_.Flock.F128) : Prop :=
  ((srcZk s t z c w cell 0).rep r.val).masked k = v + (padsZ t z cell r.val).h[k]!

include hc

/-- What the source's masked PIOP values are read from: the honest messages of the trace, at Core's coins. -/
theorem piopReadZ : Claims.ZKMal.Masked.PiopRead z (czZk s t z.table c) r ((srcZk s t z c w cell 0).rep r.val).masked
    (padsZ t z cell r.val).h (trZ t w cell) (zcZ s c r) (zwZ s t z c w cell) ((cellRandZk z c cell).1.2.1.2.1 r) :=
  ⟨fun hk => srcZk_masked_pad z c w cell r ((layZ_eq t z).symm ▸ hk), trZ_bits hc z c w cell, rhoF_czZk z c r, rfl⟩

theorem srcZ_r1ab {i : ℕ} (hi : i < 64) : SrcMasks s t z c w cell r ((layZ t z).r1ab i)
    (FlockComplete.Replay.Zc.r1ab (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m))[i]! := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).r1ab (rF_czZk z c r) hi

theorem srcZ_r1c {i : ℕ} (hi : i < 64) : SrcMasks s t z c w cell r ((layZ t z).r1c i)
    (FlockComplete.Replay.Zc.r1c (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m))[i]! := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).r1c (rF_czZk z c r) hi

theorem srcZ_ml0 {i : ℕ} (hi : i < t.m - 6) : SrcMasks s t z c w cell r ((layZ t z).ml i 0)
    (FlockComplete.Replay.Zc.msg (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m) (zcZ s c r).z
      (zcZ s c r).ρ i).1 := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).ml (rF_czZk z c r) hi Nat.zero_lt_two

theorem srcZ_ml1 {i : ℕ} (hi : i < t.m - 6) : SrcMasks s t z c w cell r ((layZ t z).ml i 1)
    (FlockComplete.Replay.Zc.msg (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m) (zcZ s c r).z
      (zcZ s c r).ρ i).2 := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).ml (rF_czZk z c r) hi Nat.one_lt_two

theorem srcZ_fa : SrcMasks s t z c w cell r (layZ t z).fa
    (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) (zcZ s c r).z (zcZ s c r).ρ (trZ t w cell).az
      (z.table.S.m - 6))[0]! := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).fa

theorem srcZ_fb : SrcMasks s t z c w cell r (layZ t z).fb
    (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) (zcZ s c r).z (zcZ s c r).ρ (trZ t w cell).bz
      (z.table.S.m - 6))[0]! := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).fb

theorem srcZ_fc : SrcMasks s t z c w cell r (layZ t z).fc
    (_root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv (zcZ s c r).z)
      (FlockComplete.Replay.Zc.r1c (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m))) := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).fc (rF_czZk z c r)

end Zc

section Lc

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

include hc

theorem srcZ_lc (k : Fin 2) {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold ((lcZ s t z c r).ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).rho.extract 0
        (t.circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < t.c.kLog - 6) :
    SrcMasks s t z c w cell r ((layZ t z).lc i k.val)
      (if k.val = 0 then (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).1
        else (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).2) := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).lc (lcReadsZ z c r) hfold hi k.isLt

theorem srcZ_zp {i : ℕ} (hi : i < 64) :
    SrcMasks s t z c w cell r ((layZ t z).zp i)
      (FlockComplete.Replay.Lc.zrT t.circuitFold z.table.S.m (trZ t w cell)
        (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r)
        (z.table.S.kLog - 6))[i]! := by
  rw [layZ_eq]
  exact (piopReadZ hc c w cell r).zp (lcReadsZ z c r) hi

end Lc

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

/-- The source holds the honest PIOP's values. -/
theorem srcPiopZ (z : ZkHidden.ZkTab t) : SrcPiopZ s t z := by
  intro hc w _ c cell n hn r extras he
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  rw [stZ_setup] at he ⊢
  refine ⟨by show 14 ≤ t.m; omega, ?_⟩
  exact
    { r1ab := fun i hi => srcZ_r1ab hc c w cell r hi
      r1c := fun i hi => srcZ_r1c hc c w cell r hi
      ml0 := fun i hi => srcZ_ml0 hc c w cell r hi
      ml1 := fun i hi => srcZ_ml1 hc c w cell r hi
      fa := srcZ_fa hc c w cell r
      fb := srcZ_fb hc c w cell r
      fc := srcZ_fc hc c w cell r
      lc := fun _ hfold _ hi => ⟨srcZ_lc hc c w cell r 0 hfold hi, srcZ_lc hc c w cell r 1 hfold hi⟩
      zp := fun _ hi => srcZ_zp hc c w cell r hi
      sv := srcZ_sv hc c w cell r hn he }

end FlockArgument.Masked
