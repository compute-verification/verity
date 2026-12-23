import Proofs.Flock.Argument.Masked.Sources.Model
import Proofs.Flock.Argument.Masked.Accepts

/-!
# The model's coins and tables read Core's coins and the honest trace

What the source-value statements (`SrcPiopZ`, `SrcLigZ`, `SrcInnerZ`) read of the table model at our table, Core's
coins and the window's cell, the deployed `PiopSrcVals`', `PiopSrcLc`'s and `SimLig`'s instance lemmas at our table:

* `srcZk_masked`, `srcZk_masked_pad`: the source's masked value is the model's view's in both branches of `outExe`
  (`abort` keeps `masked`), so `Composed.honestAt` plus the honest pad (the deployed `srcE_masked`, `srcE_masked_pad`).
* `rF_czZk`, `rhoF_czZk`, `rhoF_outZ`, `tsF_lcZ`: `czZk`'s zerocheck and lincheck coins are `zcCoins`, `lcCoins` at
  Core's coins from the repetition's first round (the deployed `rF_czExe`, `rhoF_czExe`, `rhoF_out`, `tsF_lc`).
* `trZ_bits`, `bitsZ_z`, `zcH_zk`: the model's tables are the honest trace's bits, so its honest zerocheck is the
  executable's (the deployed `trsE_bits`, `bits_z`, `zcH_exe`).

The cell's reading is `Sources/Model.lean`'s (`readPadsZ`, `readMaskZ`).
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

/-! ## The source's masked values -/

/-- **The model's view at the cell**: `viewExe` at the model witness and the cell's reading, the view both branches of
`outExe` are read off. -/
noncomputable abbrev vZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : ((tabZk z.table t).T (czZk s t z.table c)).tab.View :=
  ((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
    (cellRandZk z c cell).2

/-- **The source's masked value** at an index `k < n_E` is the model's view's, at an admitted coin vector and at a
refused one (`abort` keeps every masked value). -/
theorem srcZk_masked (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {k : ℕ}
    (hk : k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nE) :
    ((srcZk s t z c w cell 0).rep r.val).masked k = FlockLevel3.GF128.val ((vZk s t z c w cell).masked r ⟨k, hk⟩) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC, hk]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC, hk]
    rfl


/-! ## The table the view masks -/

/-- The table the model's view masks: `w`'s share with the reading's mask words. -/
noncomputable abbrev zwZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : Witness (tabZk z.table t).S.m :=
  Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1

/-- **The source's masked value is the clear value plus its pad**, below `n_E`: the view's masked value is
`Composed.honestAt` at the table `zwZ` and the reading's extra lanes, plus the reading's pad. -/
theorem srcZk_masked_honest (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {k : ℕ}
    (hk : k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nE) :
    ((srcZk s t z c w cell 0).rep r.val).masked k =
      FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
        ((cellRandZk z c cell).1.2.1.2.1 r) k + ((cellRandZk z c cell).1.2.2.1 r).1 ⟨k, hk⟩) :=
  srcZk_masked z c w cell r hk


/-! ## The coins -/

/-- Repetition `r`'s zerocheck coins at Core's coins, from its first round. -/
noncomputable abbrev zcZ (s : Setting) (c : Message × Live s) (r : Fin 2) : FlockComplete.Replay.Zc.Challenges :=
  FlockComplete.zcCoins (liveCoin s c.2) (repAt s r.val)

/-- Repetition `r`'s lincheck coins at Core's coins, after the zerocheck's `3 + (m − 6)`. -/
noncomputable abbrev lcZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    FlockComplete.Replay.Lc.Challenges :=
  FlockComplete.lcCoins (liveCoin s c.2) (repAt s r.val + 3 + (z.table.S.m - 6)) (z.table.S.kLog - 6)

/-- **The model's zerocheck vector is Core's**: the pinned coordinates, then repetition `r`'s second round. -/
theorem rF_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Composed.rF z.table t (czZk s t z.table c) r = (zcZ s c r).r z.table.S.m := by
  show _root_.Flock.pinned ++ Array.ofFn (fun i : Fin (t.m - 13) => repCoin s c.2 r.val 1 i.val) =
    _root_.Flock.pinned ++ (Array.range (z.table.S.m - 13)).map fun i => liveCoin s c.2 (repAt s r.val + 1) i
  refine congrArg (_root_.Flock.pinned ++ ·) ?_
  ext i h1 h2
  · simp only [Array.size_ofFn, Array.size_map, Array.size_range]
    rfl
  · simp only [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
    rfl

/-- **The model's residual coins are Core's**, element `0` of repetition `r`'s rounds `3 …`. -/
theorem rhoF_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    ∀ k < z.table.S.m - 6, (Composed.rhoF z.table t (czZk s t z.table c) r)[k]! = (zcZ s c r).ρ k := fun k hk => by
  unfold Composed.rhoF
  rw [getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn]
  exact congrArg (fun q => liveCoin s c.2 q 0) (Nat.add_assoc (repAt s r.val) 3 k).symm


/-! ## The trace -/

/-- **The setting's placed matrices are the model's** (`matrices_of`, from the masked setup's statement alone). -/
theorem matrices_ctx (hc : CtxZ s t) :
    ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val := by
  obtain ⟨p, sample, -, hT, hcnt, hs⟩ := hc
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
  rw [zkCoins_toExec hcnt] at hst
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' hst
  have hC := FlockSoundness.Discharge.Hidden.committed_of_commit S.parse
  have hu := (masked_tags hT).untyped
  have hW := hC.netWidths hu
  have hK := hC.netKinds hu
  have L := FlockSoundness.Discharge.Hidden.hidden_layout' hu hst (masked_pinned hT hcnt hs)
  exact fun a b => ⟨FlockSoundness.Discharge.Integrate.placedA_eqW hW hK L S.leaf a b,
    FlockSoundness.Discharge.Integrate.placedB_eqW hW hK L S.leaf a b⟩

/-- **The model's tables are the honest trace's bits**: at the table the view masks (`zwZ`, the witness masked from
the cell, `readMaskZ`), the `A·z`, `B·z` and `z` tables are the bits of the trace of `maskWZ` (`trace_bits`), each
`0` past `2^m` (the deployed `trsE_bits`). -/
theorem trZ_bits (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.Replay.Zc.bitF (trZ t w cell).az = Composed.aT z.table (zwZ s t z c w cell) ∧
      FlockComplete.Replay.Zc.bitF (trZ t w cell).bz = Composed.bT z.table (zwZ s t z c w cell) ∧
      FlockComplete.Replay.Zc.bitF (trZ t w cell).z = Composed.cT z.table (zwZ s t z c w cell) := by
  obtain ⟨bz, ba, bb⟩ := FlockComplete.ZkTables.trace_bits t z.wf.1 (matrices_ctx hc) (maskWZ t w cell)
  have htr : trZ t w cell = FlockComplete.traceOf t (maskWZ t w cell).hid.toArray 0 := by
    simp [trZ, FlockComplete.tracesOf]
  have hzw : _root_.Flock.Readable.zOf 1 (maskWZ t w cell) 0 t.m = zwZ s t z c w cell := (readMaskZ z c cell w).symm
  have hsz : (trZ t w cell).z.size = 2 ^ z.table.S.m ∧ (trZ t w cell).az.size = 2 ^ z.table.S.m ∧
      (trZ t w cell).bz.size = 2 ^ z.table.S.m := by
    rw [htr]
    simp [FlockComplete.traceOf, FlockComplete.mulBlocks]
    rfl
  refine ⟨FlockComplete.Replay.Zc.bitF_eq hsz.2.1 (fun i hi => ?_) (fun i hi => ?_),
    FlockComplete.Replay.Zc.bitF_eq hsz.2.2 (fun i hi => ?_) (fun i hi => ?_),
    FlockComplete.Replay.Zc.bitF_eq hsz.1 (fun i hi => ?_) (fun i hi => ?_)⟩
  · rw [htr]
    unfold Composed.aT
    rw [dite_eq_left hi]
    exact (ba ⟨i, hi⟩).trans (congrArg (fun z' : Witness z.table.S.m =>
      ((FlockSoundness.aVec z.table.S z' ⟨i, hi⟩).val : 𝔽)) hzw)
  · unfold Composed.aT
    exact dite_eq_right hi
  · rw [htr]
    unfold Composed.bT
    rw [dite_eq_left hi]
    exact (bb ⟨i, hi⟩).trans (congrArg (fun z' : Witness z.table.S.m =>
      ((FlockSoundness.bVec z.table.S z' ⟨i, hi⟩).val : 𝔽)) hzw)
  · unfold Composed.bT
    exact dite_eq_right hi
  · rw [htr]
    unfold Composed.cT
    rw [dite_eq_left hi]
    exact (bz ⟨i, hi⟩).trans (congrArg (fun z' : Witness z.table.S.m => ((z' ⟨i, hi⟩).val : 𝔽)) hzw)
  · unfold Composed.cT
    exact dite_eq_right hi


/-! ## The masked values below `h_ab` -/

/-- The one table's pad layout is the model's. -/
theorem layZ_eq (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : layZ t z = Composed.layOf z.table t := by
  rw [layZ, stZ_setup]
  rfl

/-- **The source's masked value below `h_ab`** is the clear value plus the honest pad (`padsZ`, `readPadsZ`)
(the deployed `srcE_masked_pad`). -/
theorem srcZk_masked_pad (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {k : ℕ} (hk : k < (layZ t z).hab) :
    ((srcZk s t z c w cell 0).rep r.val).masked k =
      FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
        ((cellRandZk z c cell).1.2.1.2.1 r) k) + (padsZ t z cell r.val).h[k]! := by
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by rw [layZ, stZ_setup]; rfl
  have hE : ((tabZk z.table t).T (czZk s t z.table c)).tab.nE = (layZ t z).hab := by
    rw [hlay]
    show (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0).len - 4 = _
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hk' : k < ((tabZk z.table t).T (czZk s t z.table c)).tab.nE := by rw [hE]; exact hk
  have hlen : (layZ t z).len = (layZ t z).tw + 1 := rfl
  have htw : (layZ t z).tw = (layZ t z).hab + 3 := rfl
  rw [srcZk_masked_honest z c w cell r hk', FlockLevel3.val_add, readPadsZ z c cell r ⟨k, hk'⟩,
    FlockComplete.padsOf_get (maskTape cell) 0 r.val (layZ t z) k (by omega) (by omega) (by omega)]
  rfl


/-- **The model's residual coins are the zerocheck's output `ρ`** at Core's coins (the deployed `rhoF_out`). -/
theorem rhoF_outZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (tr : FlockComplete.Trace) :
    Composed.rhoF z.table t (czZk s t z.table c) r =
      (FlockComplete.Replay.Zc.out z.table.S.m (zcZ s c r) tr).rho := by
  show _ = FlockComplete.Replay.pushes (zcZ s c r).ρ (z.table.S.m - 6)
  exact Claims.ZKMal.Masked.arr_eq_pushes (by unfold Composed.rhoF; exact Array.size_ofFn) (rhoF_czZk z c r)

/-- **The model's round coins are the lincheck's** (`lcCoins`) at Core's coins (the deployed `tsF_lc`). -/
theorem tsF_lcZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    Composed.tsF z.table t (czZk s t z.table c) r =
      FlockComplete.Replay.pushes (lcZ s t z c r).τ (z.table.S.kLog - 6) := by
  refine Claims.ZKMal.Masked.arr_eq_pushes (by unfold Composed.tsF; exact Array.size_ofFn) fun k hk => ?_
  unfold Composed.tsF
  rw [getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn]
  show liveCoin s c.2 (repAt s r.val + (5 + (t.m - 6) + k)) 0 =
    liveCoin s c.2 (repAt s r.val + 3 + (z.table.S.m - 6) + 2 + k) 0
  exact congrArg (fun q => liveCoin s c.2 q 0) (by show _ = repAt s r.val + 3 + (t.m - 6) + 2 + k; omega)


/-! ## Levels ≥ 1's salts -/

/-- Rep `r`'s levels ≥ 1 salts in the reading of the cell: the last field of the randomness's `Seeds`, what the view
hands `lig`. -/
noncomputable abbrev hiZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell)
    (r : Fin 2) :=
  (cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r

/-- **The reading's levels ≥ 1 salts are the cell's**: rep `r`'s salt of `cellRandZk` that `hiSalt` reads at a level
`l ≥ 1` and position `p` of the schedule is `maskTape`'s `salt 0 r l p` (the deployed `hiSalt_exe`, through
`hiEmbOf`). -/
def ReadHiZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (l p : ℕ),
    Claims.ZKMal.Masked.HiAt z.table.sch.levels l p →
      Claims.ZKMal.Masked.hiSalt z.table.sch.levels (hiZ z c cell r) l p =
        (maskTape cell).salt 0 r.val l p

/-! ## The table's extra claims -/

/-- **The table's extra claims at the link's points**: two per region, claim `i` with `m − 6` coordinates and, past its
first, region `i / 2`'s point at link point `i % 2` of Core's coins (the deployed `extras_pt`). -/
theorem extras_ptZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    {extras : Array _root_.Flock.Claim} (he : t.extraClaims (ptsLZ s c.2) = .ok extras) :
    extras.size = t.regions.size * 2 ∧ ∀ (i : ℕ) (hi : i < 2 * t.regions.size),
      (extras[i]!).x.size = t.m - 6 ∧ ((extras[i]!).x.extract 1).toList =
        Composed.regionPtOf t ((czZk s t z.table c).rest : Composed.RestOf z.table t).link ⟨i, hi⟩ := by
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  obtain ⟨p, sample, hfit, hT, hcnt, hs⟩ := hc
  have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
  have hpsz : (ptsLZ s c.2).size = 2 := by unfold ptsLZ; simp [hspec]; rfl
  have hesz : extras.size = t.regions.size * 2 := by rw [FlockDeploy.extraClaims_size he, hpsz]
  refine ⟨hesz, fun i hi => ?_⟩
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
  have hxe := Claims.ZKMal.Masked.extras_x t _ _ _ ess hess i (by rw [Array.length_toList]; exact hi)
  have hget : extras[i]! = ess.flatten[i]! := by
    rw [← heq, getElem!_def, getElem!_def, Array.getElem?_toList]
  rw [← hget] at hxe
  have hreg : t.regions.toList[i / 2]! = t.regions[i / 2]! := by
    rw [getElem!_def, getElem!_def, Array.getElem?_toList]
  have hif : (if i % 2 = 0 then Array.ofFn (ρ.link 0) else Array.ofFn (ρ.link 1)) =
      Array.ofFn (ρ.link (if i % 2 = 0 then 0 else 1)) := by
    split <;> rfl
  rw [hreg, hif] at hxe
  refine ⟨?_, ?_⟩
  · rw [hxe, Array.size_extract, FlockSoundness.Refine.regionPoint_size]; omega
  · rw [hxe, Claims.ZKMal.Masked.extract_six_one]
    rfl

/-! ## The view's table -/

/-- **The view's table is the honest trace's `z`**: at address `a`, the table `zwZ` the view masks is the bit the trace
of the witness masked from the cell holds there (`readMaskZ`, `zOf_tracesOf`; the deployed `zwL_trace`). -/
theorem zwZ_trace (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : ∀ a : Fin (2 ^ z.table.S.m),
    zwZ s t z c w cell a = _root_.Flock.Readable.toZ (trZ t w cell).z[a.val]! := fun a => by
  show Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 a = _
  rw [readMaskZ z c cell w]
  exact zOf_tracesOf (maskWZ t w cell) a

/-! ## The honest zerocheck and the witness bits -/

section Bits

variable (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
  (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)

include hc in
/-- **The model's honest zerocheck is the executable's**: `Zerocheck.honest` on the honest trace's bits, at Core's
zerocheck vector (`trZ_bits`, `rF_czZk`; the deployed `zcH_exe`). -/
theorem zcH_zk :
    Composed.zcH z.table t (czZk s t z.table c) r (zwZ s t z c w cell) =
      Composed.Zerocheck.honest (z.table.S.m - 6)
        (FlockComplete.Replay.Zc.bitF (trZ t w cell).az) (FlockComplete.Replay.Zc.bitF (trZ t w cell).bz)
        (FlockComplete.Replay.Zc.bitF (trZ t w cell).z) ((zcZ s c r).r z.table.S.m)
        (Composed.rhoF z.table t (czZk s t z.table c) r) (Composed.zcF z.table t (czZk s t z.table c) r) := by
  obtain ⟨ha, hb, hz⟩ := trZ_bits hc z c w cell
  unfold Composed.zcH
  rw [← ha, ← hb, ← hz, rF_czZk z c r]


include hc in
/-- The honest trace's `z` bits are the view's table's (`trZ_bits`; the deployed `bits_z`). -/
theorem bitsZ_z : ∀ a : Fin (2 ^ z.table.S.m),
    FlockComplete.Replay.Zc.bitF (trZ t w cell).z a.val = ((zwZ s t z c w cell a).val : 𝔽) := fun a => by
  rw [(trZ_bits hc z c w cell).2.2]
  unfold Composed.cT
  exact dite_eq_left a.isLt

end Bits

end FlockArgument.Masked
