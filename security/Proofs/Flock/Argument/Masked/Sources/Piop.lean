import Proofs.Flock.Argument.Masked.Sources.Reads
import Proofs.Flock.Argument.Masked.Sources.Guards

/-!
# `SrcPiopZ`: the PIOP's values in the source at our table

`SrcPiopZ` (`Masked/Point.lean`) is the deployed `Claims.ZKMal.Masked.PiopSrcE` at one `ZkTab` of `t`, Core's coins
and the window's cell. The deployed proof (`piopSrcE`: `src_r1ab` … `src_fc`, `src_lc0`, `src_lc1`, `src_zp`, `src_sv`)
reads its x-free facts about the model (`Composed.honestAt_r1ab` …, `Replay.Zc.r1ab_eq`, `Replay.Lc.msg_lcMsg`,
`zrT_lcV`, `switchVec_shat`, `ZkTables.zOf_maskW`) at the deployed instance; here they are read at ours.

The model's reads are `Masked/Sources/Reads.lean`'s. `srcPiopZ_of` takes the cell's reading's two facts
(`ReadPadsZ`, `ReadMaskZ`) as premises.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The zerocheck's fields -/

section Zc

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) (hP : ReadPadsZ s t z) (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

/-- Every zerocheck index is below `h_ab`. -/
theorem lt_habZ (L : _root_.Flock.Zk.PadLayout) {k : ℕ} (hk : k ≤ L.fc) : k < L.hab := by
  simp only [_root_.Flock.Zk.PadLayout.hab, _root_.Flock.Zk.PadLayout.zp, _root_.Flock.Zk.PadLayout.lc]
  omega

include hc hR hP

theorem srcZ_r1ab {i : ℕ} (hi : i < 64) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).r1ab i) =
      (FlockComplete.Replay.Zc.r1ab (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m))[i]! +
      (padsZ t z cell r.val).h[(layZ t z).r1ab i]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.r1ab, _root_.Flock.Zk.PadLayout.fc,
      _root_.Flock.Zk.PadLayout.fa]
    omega
  · have e := Composed.honestAt_r1ab z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r) i hi
    have hsz := FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm (zcZ s c r)
    rw [zcH_zk hc hR c w cell r] at e
    rw [← FlockComplete.Replay.Zc.r1ab_eq (trZ t w cell) _ _ hsz] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_r1c {i : ℕ} (hi : i < 64) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).r1c i) =
      (FlockComplete.Replay.Zc.r1c (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m))[i]! +
      (padsZ t z cell r.val).h[(layZ t z).r1c i]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.r1c, _root_.Flock.Zk.PadLayout.fc,
      _root_.Flock.Zk.PadLayout.fa]
    omega
  · have e := Composed.honestAt_r1c z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r) i hi
    have hsz := FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm (zcZ s c r)
    rw [zcH_zk hc hR c w cell r] at e
    rw [← FlockComplete.Replay.Zc.r1c_eq (trZ t w cell) _ _ hsz] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_ml0 {i : ℕ} (hi : i < t.m - 6) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).ml i 0) =
      (FlockComplete.Replay.Zc.msg (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m) (zcZ s c r).z
        (zcZ s c r).ρ i).1 + (padsZ t z cell r.val).h[(layZ t z).ml i 0]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.ml, _root_.Flock.Zk.PadLayout.fc,
      _root_.Flock.Zk.PadLayout.fa, stZ_eq]
    simp only [_root_.Flock.Setup.ofCircuit]
    omega
  · have e := Composed.honestAt_ml z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r) i 0 hi (by decide)
    have hsz := FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm (zcZ s c r)
    rw [ite_eq_left rfl, zcH_zk hc hR c w cell r,
      FlockComplete.Replay.Zc.rounds_honest (trZ t w cell) (z.table.S.m - 6) _ hsz _ (zcZ s c r).ρ _
        (rhoF_czZk z c r) _ hi] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_ml1 {i : ℕ} (hi : i < t.m - 6) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).ml i 1) =
      (FlockComplete.Replay.Zc.msg (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m) (zcZ s c r).z
        (zcZ s c r).ρ i).2 + (padsZ t z cell r.val).h[(layZ t z).ml i 1]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.ml, _root_.Flock.Zk.PadLayout.fc,
      _root_.Flock.Zk.PadLayout.fa, stZ_eq]
    simp only [_root_.Flock.Setup.ofCircuit]
    omega
  · have e := Composed.honestAt_ml z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r) i 1 hi (by decide)
    have hsz := FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm (zcZ s c r)
    rw [ite_eq_right (show ¬ (1 : ℕ) = 0 by decide), zcH_zk hc hR c w cell r,
      FlockComplete.Replay.Zc.rounds_honest (trZ t w cell) (z.table.S.m - 6) _ hsz _ (zcZ s c r).ρ _
        (rhoF_czZk z c r) _ hi] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_fa :
    ((srcZk s t z c w cell 0).rep r.val).masked (layZ t z).fa =
      (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) (zcZ s c r).z (zcZ s c r).ρ (trZ t w cell).az
        (z.table.S.m - 6))[0]! + (padsZ t z cell r.val).h[(layZ t z).fa]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.fc]
    omega
  · have e := Composed.honestAt_fa z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r)
    rw [← layZ_eq] at e
    rw [zcH_zk hc hR c w cell r, FlockComplete.Replay.Zc.finalA_honest (trZ t w cell) (z.table.S.m - 6) _
      (zcZ s c r).ρ _ (rhoF_czZk z c r)] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_fb :
    ((srcZk s t z c w cell 0).rep r.val).masked (layZ t z).fb =
      (FlockComplete.Replay.Zc.tab (z.table.S.m - 6) (zcZ s c r).z (zcZ s c r).ρ (trZ t w cell).bz
        (z.table.S.m - 6))[0]! + (padsZ t z cell r.val).h[(layZ t z).fb]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) ?_)).trans (congrArg (· + _) ?_)
  · simp only [_root_.Flock.Zk.PadLayout.fb, _root_.Flock.Zk.PadLayout.fc]
    omega
  · have e := Composed.honestAt_fb z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
      ((cellRandZk z c cell).1.2.1.2.1 r)
    rw [← layZ_eq] at e
    rw [zcH_zk hc hR c w cell r, FlockComplete.Replay.Zc.finalB_honest (trZ t w cell) (z.table.S.m - 6) _
      (zcZ s c r).ρ _ (rhoF_czZk z c r)] at e
    exact congrArg FlockLevel3.GF128.val e

theorem srcZ_fc :
    ((srcZk s t z c w cell 0).rep r.val).masked (layZ t z).fc =
      _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv (zcZ s c r).z)
        (FlockComplete.Replay.Zc.r1c (trZ t w cell) (z.table.S.m - 6) ((zcZ s c r).r z.table.S.m)) +
      (padsZ t z cell r.val).h[(layZ t z).fc]! := by
  refine (srcZk_masked_pad hP c w cell r (lt_habZ (layZ t z) le_rfl)).trans (congrArg (· + _) ?_)
  have e := Composed.honestAt_fc z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r)
  rw [← layZ_eq] at e
  have hsz := FlockComplete.Replay.Zc.r_size z.table.S.m z.table.hm (zcZ s c r)
  rw [zcH_zk hc hR c w cell r, FlockComplete.Replay.Zc.finalC_honest (trZ t w cell) (z.table.S.m - 6) _ hsz] at e
  exact congrArg FlockLevel3.GF128.val e

end Zc


/-! ## The lincheck's fields -/

section Lc

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) (hP : ReadPadsZ s t z) (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

/-- **The model's honest lincheck message is `lcMsg` at Core's coins** (the deployed `lcH_exe`). -/
theorem lcH_zk (tr : FlockComplete.Trace) (i : ℕ) :
    Composed.lcH z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i =
      Composed.Lincheck.lcMsg (2 ^ z.table.S.kLog)
        (Composed.Lincheck.lcU z.table.S (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).z
          ((lcZ s t z c r).ca 0) ((lcZ s t z c r).cb 0) (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).rho)
        (Composed.Lincheck.lcV z.table.S (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).rho
          (zwZ s t z c w cell))
        ((FlockComplete.Replay.pushes (lcZ s t z c r).τ (z.table.S.kLog - 6)).toList.map FlockSoundness.Refine.fOf)
        i := by
  have hz : Composed.zcF z.table t (czZk s t z.table c) r =
      (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).z := rfl
  have hα : (czZk s t z.table c).rest.lcAlpha r = (lcZ s t z c r).ca 0 :=
    show liveCoin s c.2 (repAt s r.val + (3 + (t.m - 6))) 0 = liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6)) 0 from
    congrArg (fun q => liveCoin s c.2 q 0) (Nat.add_assoc _ _ _).symm
  have hβ : (czZk s t z.table c).rest.lcBeta r = (lcZ s t z c r).cb 0 :=
    show liveCoin s c.2 (repAt s r.val + (4 + (t.m - 6))) 0 = liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6) + 1) 0 from
    congrArg (fun q => liveCoin s c.2 q 0) (by omega)
  unfold Composed.lcH
  rw [hz, hα, hβ, rhoF_outZ z c r tr, tsF_lcZ z c r]

include hc hR


/-- **The model's honest lincheck message is the prover's** at Core's coins, wherever the circuit fold returns `full`
(the deployed `lcH_msg`). -/
theorem lcH_msgZ {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold ((lcZ s t z c r).ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).rho.extract 0
        (t.circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < t.c.kLog - 6) :
    Composed.lcH z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i =
      (FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).1,
        FlockLevel3.GF128.of (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).2) := by
  have hm := FlockComplete.Replay.Lc.msg_lcMsg z.table.S t.circuitFold
    (FlockSoundness.Refine.stmtOf_fold t z.wf.1 (FlockSoundness.Refine.regionsOf t)) (trZ t w cell)
    (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell))
    (FlockComplete.Replay.pushes_size _ _) (zwZ s t z c w cell) (bitsZ_z hc hR c w cell) (lcZ s t z c r) full
    (FlockLevel3.fold_size t _ _ _ full hfold) hfold hi
  exact (lcH_zk c w cell r (trZ t w cell) i).trans hm.symm

include hP

theorem srcZ_lc (k : Fin 2) {full : Array _root_.Flock.F128}
    (hfold : t.circuitFold.fold ((lcZ s t z c r).ca 0)
      (_root_.Flock.skipWeights (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).z)
      ((FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).rho.extract 0
        (t.circuitFold.kLog - 6)) = .ok full)
    {i : ℕ} (hi : i < t.c.kLog - 6) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).lc i k.val) =
      (if k.val = 0 then (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).1
        else (FlockComplete.Replay.Lc.msg t.circuitFold z.table.S.m (trZ t w cell)
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) full (lcZ s t z c r) i).2) +
      (padsZ t z cell r.val).h[(layZ t z).lc i k.val]! := by
  have hlt : (layZ t z).lc i k.val < (layZ t z).hab := by
    rw [layZ_eq]
    exact Claims.ZKMal.Masked.lc_lt_hab _ (by simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new]; exact hi)
      k.isLt
  refine (srcZk_masked_pad hP c w cell r hlt).trans (congrArg (· + _) ?_)
  have e := Composed.honestAt_lc z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) i k.val hi k.isLt
  rw [← layZ_eq] at e
  rw [lcH_msgZ hc hR c w cell r hfold hi] at e
  rw [e]
  rcases k with ⟨_ | _ | _, hk⟩
  · rfl
  · rfl
  · omega

theorem srcZ_zp {i : ℕ} (hi : i < 64) :
    ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).zp i) =
      (FlockComplete.Replay.Lc.zrT t.circuitFold z.table.S.m (trZ t w cell)
        (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)) (lcZ s t z c r)
        (z.table.S.kLog - 6))[i]! + (padsZ t z cell r.val).h[(layZ t z).zp i]! := by
  have hlt : (layZ t z).zp i < (layZ t z).hab := by
    rw [layZ_eq]
    exact Claims.ZKMal.Masked.zp_lt_hab _ hi
  refine (srcZk_masked_pad hP c w cell r hlt).trans (congrArg (· + _) ?_)
  have e := Composed.honestAt_zp z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) i hi
  rw [← layZ_eq] at e
  have hz : Composed.zpH z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i =
      FlockSoundness.Model.foldAll
        ((FlockComplete.Replay.pushes (lcZ s t z c r).τ (z.table.S.kLog - 6)).toList.map FlockSoundness.Refine.fOf)
        (2 ^ z.table.S.kLog)
        (Composed.Lincheck.lcV z.table.S
          (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell)).rho (zwZ s t z c w cell)) i := by
    unfold Composed.zpH
    rw [rhoF_outZ z c r (trZ t w cell), tsF_lcZ z c r]
  have h6 := z.table.S.hk6
  have h64 : 2 ^ z.table.S.kLog / 2 ^ (z.table.S.kLog - 6) = 64 := by
    rw [Nat.pow_div (by omega) (by norm_num), show z.table.S.kLog - (z.table.S.kLog - 6) = 6 by omega]
  have hv := FlockComplete.Replay.Lc.zrT_lcV z.table.S t.circuitFold rfl (trZ t w cell)
    (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) (trZ t w cell))
    (FlockComplete.Replay.pushes_size _ _) (zwZ s t z c w cell) (bitsZ_z hc hR c w cell) (lcZ s t z c r)
    (z.table.S.kLog - 6) (k := i) (by rw [h64]; exact hi)
  exact congrArg FlockLevel3.GF128.val ((e.trans hz).trans hv.symm)

end Lc


/-! ## The ring switch's field -/

section Sv

variable (hc : CtxZ s t) {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

/-- **The source's masked claim `2r + k`'s switched vector is the view's `ŝ`**, where rep `r`'s opening check passes:
at an admitted coin vector every `ŝ` is sent, and at a refused one `abort` keeps those whose rank check passed. -/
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

/-- **The source's region claim `k − 2`'s switched vector is the view's**, unguarded. -/
theorem srcZk_sv_region {k : ℕ} (hk2 : ¬ k < 2) (hkr : k - 2 < ((tabZk z.table t).T (czZk s t z.table c)).tab.nR) :
    ((srcZk s t z c w cell 0).rep r.val).sv k =
      Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sReg ⟨k - 2, hkr⟩ v) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, hk2, hkr]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, hk2, hkr]
    rfl

include hc hR

/-- **Masked claim `2r + k`'s `ŝ` is the honest trace's switched vector** of a claim whose point past its first
coordinate is the rank check's point `2r + k` (the deployed `sv_masked`). -/
theorem sv_maskedZ (hm7 : 7 ≤ t.m) (k : ℕ) (h4 : 2 * r.val + k < _root_.Flock.Zk.RANK_POINTS)
    (cl : _root_.Flock.Claim) (hx6 : cl.x.size = t.m - 6)
    (hpt : Composed.pointsOf ((czZk s t z.table c).rest : Composed.RestOf z.table t) ⟨2 * r.val + k, h4⟩ =
      cl.x.toList.drop 1) :
    (Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩ v)) =
      FlockComplete.switchVec (trZ t w cell) cl := by
  obtain ⟨hnd, hlt⟩ := Composed.maskWordsOf_ok t z.mask.m z.mask.mask
  apply Array.ext
  · rw [Array.size_ofFn, FlockComplete.Replay.Rs.switchVec_size]
  · intro v hv hv'
    have hv128 : v < 128 := by rwa [Array.size_ofFn] at hv
    rw [Array.getElem_ofFn]
    have e1 := FlockComplete.Replay.Rs.switchVec_shat hm7 cl hx6 _ (zwZ s t z c w cell) (bitsZ_z hc hR c w cell)
      ⟨v, hv128⟩
    rw [getElem!_pos _ v hv'] at e1
    have hp : (cl.x.extract 1).toList = Composed.pointsOf ((czZk s t z.table c).rest :
        Composed.RestOf z.table t) ⟨2 * r.val + k, h4⟩ := by
      rw [Composed.extract_one_toList, hpt]
    refine (e1.trans ((Composed.RingSwitch.shat_eqWord hm7 cl hx6 _ _).trans ?_)).symm
    rw [hp]
    exact (Composed.sHat_shat t hm7 (witZk z.table t w) rfl (cellRandZk z c cell).1.1 hnd hlt
      (fun y => FlockSoundness.Refine.fOf (Composed.eqWord (Composed.pointsOf ((czZk s t z.table c).rest :
        Composed.RestOf z.table t) ⟨2 * r.val + k, h4⟩) y)) ⟨v, hv128⟩).symm

/-- **Region claim `i`'s `ŝ` is the honest trace's switched vector** of a claim whose point past its first coordinate is
the region's point at the link (the deployed `sv_region`). -/
theorem sv_regionZ (hm7 : 7 ≤ t.m) (i : Fin (2 * t.regions.size)) (cl : _root_.Flock.Claim)
    (hx6 : cl.x.size = t.m - 6)
    (hpt : (cl.x.extract 1).toList = Composed.regionPtOf t
      ((czZk s t z.table c).rest : Composed.RestOf z.table t).link i) :
    (Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sReg i v)) =
      FlockComplete.switchVec (trZ t w cell) cl := by
  have hwo := Composed.avoidsMask_words (FailClosed.avoidsMask_of_shapeOk z.wf.2 z.hzk)
  apply Array.ext
  · rw [Array.size_ofFn, FlockComplete.Replay.Rs.switchVec_size]
  · intro v hv hv'
    have hv128 : v < 128 := by rwa [Array.size_ofFn] at hv
    rw [Array.getElem_ofFn]
    have e1 := FlockComplete.Replay.Rs.switchVec_shat hm7 cl hx6 _ (zwZ s t z c w cell) (bitsZ_z hc hR c w cell)
      ⟨v, hv128⟩
    rw [getElem!_pos _ v hv'] at e1
    refine (e1.trans ((Composed.RingSwitch.shat_eqWord hm7 cl hx6 _ _).trans ?_)).symm
    rw [hpt]
    show _ = ∑ y : Fin (2 ^ (t.m - 7)), FlockSoundness.Refine.fOf (Composed.eqWord
      (Composed.regionPtOf t ((czZk s t z.table c).rest : Composed.RestOf z.table t).link i) y.val) *
        FlockSoundness.ZK.Table.castF (F := 𝔽) (Composed.wordBit (witZk z.table t w) y.val v)
    refine Finset.sum_congr rfl fun y _ => ?_
    by_cases hy : y.val ∈ Composed.maskWordsOf t
    · rw [Composed.regions_off_of_words z.mask.m hwo _ i y.val hy, FlockSoundness.Refine.fOf_zero,
        zero_mul, zero_mul]
    · refine congrArg (FlockSoundness.Refine.fOf (Composed.eqWord (Composed.regionPtOf t
        ((czZk s t z.table c).rest : Composed.RestOf z.table t).link i) y.val) * ·) ?_
      have hz := Composed.zWith_off t hm7 (witZk z.table t w) rfl (cellRandZk z c cell).1.1 y ⟨v, hv128⟩ hy
      rw [Composed.castF_eq]
      unfold Composed.wordBit
      rw [dite_eq_left (show 128 * y.val + v < 2 ^ (tabZk z.table t).S.m from (FlockSoundness.addr128 hm7 y ⟨v, hv128⟩).isLt)]
      exact congrArg (fun b : ZMod 2 => ((b.val : ℕ) : 𝔽)) hz

/-- **`PiopSrc`'s ring-switch field at our source** (the deployed `src_sv_abc`, `src_sv`): wherever repetition `r`'s
ring-switch body `k` is sent before round `n` with no refusal seen, switched vector `k` is the honest trace's of claim
`k`: the zerocheck's and lincheck's claims at Core's coins (their rank check seen, so passed: `passesZ_of`), then the
statement's extra claims at the link's points. -/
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
  have hkm : t.c.kLog ≤ t.m := z.wf.1.hk
  have hfk : t.circuitFold.kLog = t.c.kLog := rfl
  set tr := trZ t w cell with htr
  set zc := FlockComplete.Replay.Zc.out t.m (zcZ s c r) tr with hzc
  set lc := FlockComplete.Replay.Lc.out t.circuitFold t.m tr zc (lcZ s t z c r) with hlc
  set A := _root_.Flock.abcClaims t.m t.c.kLog zc lc with hA
  have hA2 : A.size = 2 := rfl
  rcases Nat.lt_or_ge k 2 with hk2 | hk2
  · have h4 : 2 * r.val + k < _root_.Flock.Zk.RANK_POINTS := by
      have := r.isLt; simp only [_root_.Flock.Zk.RANK_POINTS]; omega
    have hpass := passesZ_of hc z c hn r .opening (by
      show rankSlotZ s t r.val ≤ n
      unfold rankSlotZ
      omega)
    rw [srcZk_sv_masked c w cell r hk2 h4 hpass]
    rw [FlockComplete.Replay.get_left (show k < A.size by rw [hA2]; exact hk2)]
    have hρ := rhoF_outZ z c r tr
    have hR' := rF_czZk z c r
    have hT := congrArg Array.reverse (tsF_lcZ z c r)
    have hpt : Composed.pointsOf ((czZk s t z.table c).rest : Composed.RestOf z.table t)
        ⟨2 * r.val + k, h4⟩ = (A[k]!).x.toList.drop 1 := by
      show ((Composed.claimsOf ((czZk s t z.table c).rest : Composed.RestOf z.table t)
        (if 2 * r.val + k < 2 then 0 else 1))[(2 * r.val + k) % 2]!).x.toList.drop 1 = _
      rw [show (2 * r.val + k) % 2 = k by omega, Composed.rep_of_lt r (2 * r.val + k) (by omega)]
      unfold Composed.claimsOf
      interval_cases k
      · exact congrArg (fun a : Array _root_.Flock.F128 => a.toList.drop 1)
          (FlockComplete.Replay.abc_x (z₁ := ⟨_, _, _, _, _, _⟩) (z₂ := zc) (l₁ := ⟨_, _, _⟩) (l₂ := lc) hρ hR' hT).1
      · exact congrArg (fun a : Array _root_.Flock.F128 => a.toList.drop 1)
          (FlockComplete.Replay.abc_x (z₁ := ⟨_, _, _, _, _, _⟩) (z₂ := zc) (l₁ := ⟨_, _, _⟩) (l₂ := lc) hρ hR' hT).2
    have hx6 : (A[k]!).x.size = t.m - 6 := by
      interval_cases k
      · show ((FlockComplete.Replay.pushes (lcZ s t z c r).τ (t.circuitFold.kLog - 6)).reverse ++
          (FlockComplete.Replay.pushes (zcZ s c r).ρ (t.m - 6)).extract (t.c.kLog - 6) (t.m - 6)).size = t.m - 6
        rw [Array.size_append, Array.size_reverse, FlockComplete.Replay.pushes_size, Array.size_extract,
          FlockComplete.Replay.pushes_size, Nat.min_self]
        omega
      · exact FlockComplete.Replay.Zc.r_size t.m (by omega) (zcZ s c r)
    exact sv_maskedZ hc hR c w cell r hm7 k h4 _ hx6 hpt
  · obtain ⟨p, sample, hfit, hT, hcnt, hs⟩ := hc
    have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
    have hpsz : (ptsLZ s c.2).size = 2 := by unfold ptsLZ; simp [hspec]; rfl
    have hesz : extras.size = t.regions.size * 2 := by rw [FlockDeploy.extraClaims_size he, hpsz]
    have hkr : k - 2 < 2 * t.regions.size := by
      rw [Array.size_append, hA2, hesz] at hk; omega
    rw [srcZk_sv_region c w cell r (show ¬ k < 2 by omega) hkr]
    rw [FlockComplete.Replay.get_right (show A.size ≤ k by rw [hA2]; omega), hA2]
    set ρ := ((czZk s t z.table c).rest : Composed.RestOf z.table t) with hρdef
    obtain ⟨ess, hess, heq⟩ := FlockSoundness.Refine.extraClaims_ok t (ptsLZ s c.2) extras he
    have hlink : (ptsLZ s c.2).toList = [Array.ofFn (ρ.link 0), Array.ofFn (ρ.link 1)] := by
      have hp : ∀ p : Fin 2, (Array.range s.spec.mPts).map (fun i => liveCoin s c.2 0 (p.val * s.spec.mPts + i)) =
          Array.ofFn (ρ.link p) := by
        intro p
        apply Array.ext
        · simp [hspec]
          rfl
        · intro i h1 h2
          rw [Array.getElem_map, Array.getElem_range, Array.getElem_ofFn]
          rfl
      apply List.ext_getElem
      · simp [ptsLZ, hspec]
        rfl
      · intro i h1 h2
        have hi2 : i < 2 := by
          have h := h1
          simp only [ptsLZ, Array.length_toList, Array.size_map, Array.size_range, hspec] at h
          exact h
        rw [Array.getElem_toList]
        simp only [ptsLZ, Array.getElem_map, Array.getElem_range]
        interval_cases i
        · exact hp 0
        · exact hp 1
    rw [hlink] at hess
    have hxe := Claims.ZKMal.Masked.extras_x t _ _ _ ess hess (k - 2) (by rw [Array.length_toList]; exact hkr)
    have hget : extras[k - 2]! = ess.flatten[k - 2]! := by
      rw [← heq, getElem!_def, getElem!_def, Array.getElem?_toList]
    rw [← hget] at hxe
    have hreg : t.regions.toList[(k - 2) / 2]! = t.regions[(k - 2) / 2]! := by
      rw [getElem!_def, getElem!_def, Array.getElem?_toList]
    have hif : (if (k - 2) % 2 = 0 then Array.ofFn (ρ.link 0) else Array.ofFn (ρ.link 1)) =
        Array.ofFn (ρ.link (if (k - 2) % 2 = 0 then 0 else 1)) := by
      split <;> rfl
    rw [hreg, hif] at hxe
    have hx6 : (extras[k - 2]!).x.size = t.m - 6 := by
      rw [hxe, Array.size_extract, FlockSoundness.Refine.regionPoint_size]; omega
    have hpt : ((extras[k - 2]!).x.extract 1).toList = Composed.regionPtOf t ρ.link ⟨k - 2, hkr⟩ := by
      rw [hxe, Claims.ZKMal.Masked.extract_six_one]
      rfl
    exact sv_regionZ ⟨p, sample, hfit, hT, hcnt, hs⟩ hR c w cell hm7 ⟨k - 2, hkr⟩ _ hx6 hpt

end Sv

/-! ## `SrcPiopZ` -/

/-- **`SrcPiopZ`, at the reading's pads and mask words** (`ReadPadsZ`, `ReadMaskZ`): the deployed `piopSrcE` at our
table. The table has at least `14` variables (`m ≥ 25` at a `--zk` schedule), and repetition `r`'s source is at Core's
coins from its first round `repAt s r` (`PiopSrc`): its masked values are the honest prover's messages at the
zerocheck's and lincheck's indices plus the honest pads, and its switched vectors are the honest trace's wherever they
are sent before `n`. -/
theorem srcPiopZ_of {z : ZkHidden.ZkTab t} (hR : ReadMaskZ s t z) (hP : ReadPadsZ s t z) : SrcPiopZ s t z := by
  intro hc w _ c cell n hn r extras he
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  rw [stZ_eq] at he ⊢
  refine ⟨by show 14 ≤ t.m; omega, ?_⟩
  exact
    { r1ab := fun i hi => srcZ_r1ab hc hR hP c w cell r hi
      r1c := fun i hi => srcZ_r1c hc hR hP c w cell r hi
      ml0 := fun i hi => srcZ_ml0 hc hR hP c w cell r hi
      ml1 := fun i hi => srcZ_ml1 hc hR hP c w cell r hi
      fa := srcZ_fa hc hR hP c w cell r
      fb := srcZ_fb hc hR hP c w cell r
      fc := srcZ_fc hc hR hP c w cell r
      lc := fun _ hfold _ hi => ⟨srcZ_lc hc hR hP c w cell r 0 hfold hi, srcZ_lc hc hR hP c w cell r 1 hfold hi⟩
      zp := fun _ hi => srcZ_zp hc hR hP c w cell r hi
      sv := srcZ_sv hc hR c w cell r hn he }

end FlockArgument.Masked
