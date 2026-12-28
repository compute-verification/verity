import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Claims.ZK.Round0
import Proofs.Flock.Claims.ZK.ExeLayout
import Proofs.Flock.Claims.ZK.Round1Root
import Proofs.Flock.Claims.Complete.ZkTables.MaskFree

/-!
# The table model at our table: the cell's reading is the honest prover's tape

The window's cell read as the model's randomness (`cellRandZk`, the deployed `TapeLayout.exe`'s reading at one table,
`readZ`) agrees field by field with the honest prover's tape `maskTape cell`: the mask slot, so the model's lanes read
the witness masked from the cell (`zWith_readZ`, `readMaskZ`, `lanes_readZ`), the pads (`readPadsZ`), the lane paddings,
extra lanes and their paddings (`lanePads_readZ`), and the level-0 salts (`salt0_readZ`); and the model's pads leaf is
the honest prover's (`padExeZ`). With the sizes of a `ZkTab`'s table (`tabSizesZ`, `tabZ_z`, `padN_boundsZ`), the
deployed `tabSizes`, `tabC_z`, `padN_bounds`, `agrees0_exe`, `zOf_ofLayout`, `exeOf_pads` at any `ZkTab`.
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

/-! ## The sizes of a `ZkTab`'s table -/

/-- Level 0 of a `ZkTab`'s `--zk` schedule. -/
abbrev lv0Z (z : ZkHidden.ZkTab t) : _root_.Flock.Level := z.sch.levels.getD 0 default

/-- **A `ZkTab`'s level-0 sizes** as `Composed.coinedOf_col0At` reads them (the deployed `tabSizes`, at any `ZkTab`). -/
theorem tabSizesZ (z : ZkHidden.ZkTab t) :
    z.table.t ≤ 2 ^ (z.table.sch.level₀.logCols + 1) ∧
      z.table.sch.level₀.logCols + 1 ≤ z.table.sch.level₀.logLen ∧
      z.table.sch.level₀.logCols = (lv0Z z).cols := by
  obtain ⟨-, hr, -, ht, hl, -⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  have hc : z.table.sch.level₀.logCols = (lv0Z z).cols := by
    show (schedOf z.sch).level₀.logCols = _
    rw [hl]
    rfl
  have hL : z.table.sch.level₀.logLen = (lv0Z z).cols + (lv0Z z).rate := by
    show (schedOf z.sch).level₀.logLen = _
    rw [hl]
    rfl
  refine ⟨?_, ?_, hc⟩
  · rw [hc]
    exact le_trans ht (Nat.pow_le_pow_right (by norm_num) (Nat.le_succ _))
  · rw [hc, hL]
    exact Nat.add_le_add_left hr _

/-- **A `ZkTab`'s table sizes from its level 0** (the deployed `tabC_z`, at any `ZkTab`). -/
theorem tabZ_z (z : ZkHidden.ZkTab t) :
    (tabZk z.table t).z.nL = 2 ^ (lv0Z z).lanes ∧ (tabZk z.table t).z.L = 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.tpad = z.tPad ∧ z.tPad ≤ 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.nS + (tabZk z.table t).z.nU = 2 ^ (lv0Z z).d ∧
      (lv0Z z).lanes + (lv0Z z).cols + 7 = (tabZk z.table t).S.m := by
  obtain ⟨hd, hr, hl, ht, h0, hp⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  obtain ⟨-, -, hc⟩ := tabSizesZ z
  simp only [lv0Z] at hc ⊢
  have hL : z.table.sch.level₀.logLen = (z.sch.levels.getD 0 default).d := by
    show (schedOf z.sch).level₀.logLen = _
    rw [h0, hd]
    rfl
  refine ⟨?_, ?_, rfl, ht, ?_, ?_⟩
  · show 2 ^ (schedOf z.sch).k0 = _
    rw [show (schedOf z.sch).k0 = z.sch.k0 from rfl, ← hl]
  · show 2 ^ z.table.sch.level₀.logCols = _
    rw [hc]
  · show z.tPad + (2 ^ z.table.sch.level₀.logLen - z.tPad) = _
    rw [hL]
    have : z.tPad ≤ 2 ^ (z.sch.levels.getD 0 default).d :=
      le_trans ht (Nat.pow_le_pow_right (by norm_num) (by omega))
    omega
  · show _ = t.m
    rw [hl]
    exact hp

/-! ## The cell's reading is the honest prover's tape -/

/-- The cell's reading at our table: the base, the leaves' salts and the ideal seeds (`exeRead`). -/
noncomputable abbrev readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) :=
  Claims.ZKMal.Masked.exeRead (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z)
    (Claims.ZKMal.Masked.hiEmbOf z.table.sch.levels (Claims.ZKMal.Masked.hi_le z)) cell

/-- **The model's lanes read the witness masked from the cell** (the deployed `zOf_ofLayout`, at one table): the mask
slot the cell's reading draws, in `maskWordsOf` order, is `maskTape cell`'s mask words. -/
theorem zWith_readZ (z : ZkHidden.ZkTab t) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    zWith t (witZk z.table t w) (readZ z cell).1.1 = _root_.Flock.Readable.zOf 1 (maskWZ t w cell) 0 t.m := by
  have e := FlockComplete.ZkTables.zOf_maskW #[t] w (maskTape cell).mask (c := 0) (by simp)
  refine Eq.trans ?_ e.symm
  congr 1
  funext k v
  have hk : k.val < 2 ^ 35 :=
    lt_of_lt_of_le k.isLt (Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z).nMask
  show (readZ z cell).1.1 k v = _root_.Flock.Readable.toZ (((maskTape cell).mask 0 k.val).bit v.val)
  simp only [maskTape, hk, ↓reduceDIte, ↓reduceIte]
  exact (Claims.ZKMal.Masked.toZ_wordOfBits _ v).symm

/-- The one table's setup is `t`'s. -/
theorem stZ_setup (t : _root_.Flock.Stmt) : stZ t = _root_.Flock.Setup.ofCircuit t := by
  simp [stZ, FlockDeploy.tabsOf]

theorem stZ_m (t : _root_.Flock.Stmt) : (stZ t).m = t.m := by rw [stZ_setup]; rfl

/-- **Table bit `a` of a one-table witness is its trace's** (`zOf_traces` at `tracesOf`). -/
theorem zOf_tracesOf (w : Claims.Flock.Wit) (a : Fin (2 ^ t.m)) :
    _root_.Flock.Readable.zOf 1 w 0 t.m a =
      _root_.Flock.Readable.toZ (FlockComplete.tracesOf #[t] w)[0]!.z[a.val]! := by
  have h0 : (#[t] : Array _root_.Flock.Stmt)[0]! = t := rfl
  rw [FlockComplete.tracesOf, Refine.getElem!_range_map _ (by simp)]
  simp only [FlockComplete.traceOf, h0, Nat.zero_mul, Nat.zero_add]
  rw [Refine.getElem!_range_map _ a.isLt, Array.getD_eq_getD_getElem?, List.getElem?_toArray,
    ← List.getD_eq_getElem?_getD]
  simp [_root_.Flock.Readable.zOf]

/-- **The model's lane `l`, column `col`, at the cell's reading is the honest packed table's word**
`col·2^lanes + l` (the deployed `lanes_tabC`, at one table). -/
theorem lanes_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (l : Fin (tabZk z.table t).z.nL) (col : Fin (tabZk z.table t).z.L) :
    ((tabZk z.table t).T (czZk s t z.table c)).lanes (witZk z.table t w) (readZ z cell).1.1 l col =
      fOf (FlockComplete.packed (trZ t w cell) (stZ t).m)[col.val * 2 ^ (lv0Z z).lanes + l.val]! := by
  obtain ⟨hnL, hL, -, -, -, hm⟩ := tabZ_z z
  rw [show ((tabZk z.table t).T (czZk s t z.table c)).lanes = fun w u l col =>
      Composed.wordOf (Composed.zWith t w u) (l.val + (tabZk z.table t).z.nL * col.val) from
    Composed.coinedOf_lanes _ z.table t _]
  show Composed.wordOf (Composed.zWith t (witZk z.table t w) (readZ z cell).1.1)
    (l.val + (tabZk z.table t).z.nL * col.val) = _
  rw [zWith_readZ, show (tabZk z.table t).z.nL * col.val = 2 ^ (lv0Z z).lanes * col.val by rw [hnL]]
  have hm' : (tabZk z.table t).S.m = t.m := rfl
  have hy : l.val + 2 ^ (lv0Z z).lanes * col.val < 2 ^ (t.m - 7) := by
    have h1 : l.val < 2 ^ (lv0Z z).lanes := lt_of_lt_of_eq l.isLt hnL
    have h2 : col.val < 2 ^ (lv0Z z).cols := lt_of_lt_of_eq col.isLt hL
    rw [← hm', ← hm, show (lv0Z z).lanes + (lv0Z z).cols + 7 - 7 = (lv0Z z).lanes + (lv0Z z).cols by omega, pow_add]
    calc l.val + 2 ^ (lv0Z z).lanes * col.val < 2 ^ (lv0Z z).lanes * (col.val + 1) := by rw [mul_add]; omega
      _ ≤ 2 ^ (lv0Z z).lanes * 2 ^ (lv0Z z).cols := Nat.mul_le_mul_left _ h2
  have e := FlockComplete.wordOf_packed (M := t.m) (trZ t w cell) _ (fun a => zOf_tracesOf (maskWZ t w cell) a) hy
    (by have := ZkHidden.ZkTab.hm z; omega)
  rw [stZ_m, show col.val * 2 ^ (lv0Z z).lanes + l.val = l.val + 2 ^ (lv0Z z).lanes * col.val by ring]
  exact e

/-- The cell's lane paddings, extra lanes and their paddings are `maskTape cell`'s (the deployed `agrees0_exe`'s `pad`,
`ext`, `extPad`, at one table). -/
theorem lanePads_readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) :
    (∀ (l : Fin (tabZk z.table t).z.nL) (k : Fin (tabZk z.table t).z.tpad),
      (readZ z cell).1.2.1.1 l k = fOf ((maskTape cell).lanePad 0 l.val k.val)) ∧
    (∀ (r i : Fin 2) (col : Fin (tabZk z.table t).z.L),
      (readZ z cell).1.2.1.2.1 r i col = fOf ((maskTape cell).extra 0 (2 * r.val + i.val) col.val)) ∧
    (∀ (r i : Fin 2) (k : Fin (tabZk z.table t).z.tpad),
      (readZ z cell).1.2.1.2.2 r i k =
        fOf ((maskTape cell).lanePad 0 (2 ^ (lv0Z z).lanes + (2 * r.val + i.val)) k.val)) := by
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  refine ⟨fun l k => ?_, fun r i col => ?_, fun r i k => ?_⟩
  · change cell.1.2.1.1 (Claims.ZKMal.Masked.laneEmb hz l) (Fin.castLE hz.tpad k) =
      Claims.ZKMal.Masked.fAt (0 : _root_.Flock.F128) (fun l' => Claims.ZKMal.Masked.fAt (0 : _root_.Flock.F128)
        ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.1.1 l') k.val) l.val
    exact Claims.ZKMal.Masked.lanePad_at (fun _ => cell) hc _ rfl _
  · change cell.1.2.1.2 r i (Fin.castLE hz.L col) =
      Claims.ZKMal.Masked.ext4 (fun r i' => Claims.ZKMal.Masked.fAt (0 : _root_.Flock.F128)
        ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.1.2 r i') col.val) (0 : _root_.Flock.F128)
        (2 * r.val + i.val)
    exact Claims.ZKMal.Masked.extra_at (fun _ => cell) hc r i _
  · change cell.1.2.1.1 (Claims.ZKMal.Masked.extEmb hz (r, i)) (Fin.castLE hz.tpad k) =
      Claims.ZKMal.Masked.fAt (0 : _root_.Flock.F128) (fun l' => Claims.ZKMal.Masked.fAt (0 : _root_.Flock.F128)
        ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.1.1 l') k.val) (2 ^ (lv0Z z).lanes + (2 * r.val + i.val))
    exact Claims.ZKMal.Masked.lanePad_at (fun _ => cell) hc _ (congrArg (· + (2 * r.val + i.val)) (tabZ_z z).1) _

/-- The cell's level-0 salt at tree position `p` is `maskTape cell`'s (the deployed `agrees0_exe`'s `salt`). -/
theorem salt0_readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell)
    (p : Fin ((tabZk z.table t).z.nS + (tabZk z.table t).z.nU)) :
    ZkView.saltBytes ((readZ z cell).2.1 (.inl p)) = FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 p.val) := by
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hp : p.val < Claims.ZKMal.Masked.schMax + Claims.ZKMal.Masked.schMax :=
    lt_of_lt_of_le p.isLt (Nat.add_le_add hz.nS hz.nU)
  change ZkView.saltBytes (cell.2.1.1 (Fin.castLE (Nat.add_le_add hz.nS hz.nU) p)) =
    FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.saltAt (Claims.ZKMal.Masked.cellAt (fun _ => cell) 0) 0 0 p.val)
  rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc]
  unfold Claims.ZKMal.Masked.saltAt
  rw [ite_eq_left rfl, ite_eq_left rfl, Claims.ZKMal.Masked.fAt_lt _ _ hp,
    Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.saltBytes_size _)]
  rfl

open Claims.ZKMal.Masked in
/-- **The cell's levels ≥ 1 salts are `maskTape cell`'s** (the deployed `hiSalt_exe`, at one table): rep `r`'s salt
that `hiSalt` reads, in the model's randomness at the cell, at a level `l ≥ 1` and position `p` of the schedule is
`salt 0 r l p`. -/
theorem saltHi_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : ExeCell) (r : Fin 2) {l p : ℕ}
    (h : HiAt z.table.sch.levels l p) :
    hiSalt z.table.sch.levels ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r) l p =
      (maskTape cell).salt 0 r.val l p := by
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hn : Composed.hiCount z.table ≤ schMax := hi_le z
  have hk : hiOff z.table.sch.levels l + p < Composed.hiCount z.table := by
    have := hiOff_add_lt h
    unfold Composed.hiCount
    omega
  have hl' : l < schMax + 1 := by
    have := le_sum_tail h
    unfold Composed.hiCount at hn
    omega
  have hp' : p < schMax := by omega
  have hq : HiV z.table.sch.levels (⟨l, hl'⟩, ⟨p, hp'⟩) := h
  have hl0 : l ≠ 0 := by have := h.1; omega
  have he : hiEmbOf z.table.sch.levels hn ⟨hiIdx z.table.sch.levels (⟨l, hl'⟩, ⟨p, hp'⟩), hk⟩ =
      .inl (⟨l, hl'⟩, ⟨p, hp'⟩) := hiEmbOf_hiIdx _ hn hq hk
  have hR : saltAt (cellAt (fun _ => cell) 0) r.val l p =
      ZkView.saltBytes ((cell.1.2.2.2.2.2.2.2.2.2 r).1 (⟨l, hl'⟩, ⟨p, hp'⟩)) := by
    rw [cellAt_lt (fun _ => cell) hc]
    simp only [saltAt, fAt, hl0, r.isLt, hl', hp', ↓reduceIte, ↓reduceDIte]
  unfold hiSalt
  rw [ite_eq_left h, fAt_lt _ _ hk]
  show ZkView.saltBytes ((Sum.elim (cell.1.2.2.2.2.2.2.2.2.2 r).1 (cell.1.2.2.2.2.2.2.2.2.2 r).2 ∘
    hiEmbOf z.table.sch.levels hn) ⟨hiIdx z.table.sch.levels (⟨l, hl'⟩, ⟨p, hp'⟩), hk⟩) = _
  rw [Function.comp_apply, he, Sum.elim_inl]
  exact hR.symm

/-! ## Level 0's leaves -/

/-- `cellRandZk` is the table's randomness at the cell's reading (`tabRand`). -/
theorem cellRandZk_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    cellRandZk z c cell =
      (((tabZk z.table t).T (czZk s t z.table c)).randOf
          (Claims.ZKMal.baseWith ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).1 (readZ z cell).2.1)
          (readZ z cell).2.2,
        Claims.ZKMal.hidOf ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).2.1) := rfl

/-! ## The pads leaves -/

/-- **A `ZkTab`'s pads code has `Q ≤ n ≤ 2^63` positions** (the deployed `padN_bounds`, at any `ZkTab`). -/
theorem padN_boundsZ (z : ZkHidden.ZkTab t) :
    _root_.Flock.Zk.Q ≤ Composed.padNOf z.table t ∧ Composed.padNOf z.table t ≤ 2 ^ 63 := by
  have hN : Composed.padNOf z.table t = ZkExec.innerN (ZkLink.layOf t z.sch) := rfl
  have hL := z.hL
  have h64 := z.hN
  rw [hN]
  refine ⟨le_trans (by simp [_root_.Flock.Zk.Q, _root_.Flock.Zk.K_PAD]) hL, ?_⟩
  have hp := FlockComplete.innerCols_pow ((ZkLink.layOf t z.sch).len + _root_.Flock.Zk.K_PAD)
  unfold ZkExec.innerN at h64 ⊢
  rw [hp] at h64 ⊢
  exact Nat.pow_le_pow_right (by norm_num) (by
    have := (Nat.pow_lt_pow_iff_right (by norm_num : 1 < 2)).1 h64
    omega)

/-- **Rep `r`'s pads column at tree position `p`** is `padColAt` at `X = p + 1`, at every coin (the deployed
`colPAt_tabC`, at any `ZkTab`). -/
theorem colPAtZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Model.Witness (tabZk z.table t).S.m)
    (b : ZkView.Base (tabZk z.table t).z (tabZk z.table t).Hi) (r : Fin 2)
    (p : Fin ((tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU)) :
    ((tabZk z.table t).T (czZk s t z.table c)).colPAt w b r p =
      Composed.padColAt (z := (tabZk z.table t).z)
        ⟨(_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.table.sch.k0).fa, Nat.lt_of_succ_lt (Composed.fa_lt z.table t)⟩
        ⟨(_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.table.sch.k0).fb, Composed.fa_lt z.table t⟩
        (Composed.padLenOf z.table t) b r p.val :=
  Composed.coinedOf_colPAt _ z.table t _ (padN_boundsZ z).1 (padN_boundsZ z).2 w b r p

/-- **The cell's pads at the tape's layout**: rep `r`'s pad `k` on `maskTape`'s tape is the cell's (`exeTape`). -/
theorem maskTape_h (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).h 0 r.val k.val) = cell.1.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val) = _
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt

/-- Rep `r`'s `μ` entry `k` on `maskTape`'s tape is the cell's (`exeTape`). -/
theorem maskTape_mu (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt

/-- **The cell's pads are `maskTape cell`'s, entry by entry**, at repetition `r` and the layout `L`: `h ‖ pad_h` at pad
`i`'s layout index is the table's pad `i` (`padH`), `μ ‖ pad_μ` there is the cell's `μ`, and entry `n_E + 4 + k` of each
is padding symbol `k`. -/
theorem pads_readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    let L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0
    let pd := FlockComplete.padsOf (maskTape cell) 0 r.val L
    let B : ZkView.Base (tabZk z.table t).z (tabZk z.table t).Hi := (readZ z cell).1
    L.len = (tabZk z.table t).z.nE + 4 ∧
      (pd.h ++ pd.padH).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad ∧
      (pd.mu ++ pd.padMu).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad ∧
      (∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
        Composed.padH (nE := (tabZk z.table t).z.nE) ⟨L.fa, Nat.lt_of_succ_lt (Composed.fa_lt z.table t)⟩
          ⟨L.fb, Composed.fa_lt z.table t⟩ (B.2.2.1 r) i) ∧
      (∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = B.2.2.2.2.2.1 r i) ∧
      (∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.1 r k) ∧
      ∀ k : Fin (tabZk z.table t).z.nPad,
        fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
  intro L pd B
  have hL : L = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := rfl
  have hpd : pd = FlockComplete.padsOf (maskTape cell) 0 r.val L := rfl
  have hB : B = (readZ z cell).1 := rfl
  set T := maskTape cell with hT
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hE : (tabZk z.table t).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hlen : L.len = (tabZk z.table t).z.nE + 4 := by
    rw [hE]
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
  have hE64 : (tabZk z.table t).z.nE ≤ 2 ^ 64 := hz.nE
  have hfa : L.fa < L.fb := by simp only [_root_.Flock.Zk.PadLayout.fb]; omega
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have htx : L.tx = L.hab + 1 := rfl
  have hty : L.ty = L.hab + 2 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  have hhs := FlockComplete.padsOf_size T 0 r.val L
  have hpH : (FlockComplete.padsOf T 0 r.val L).padH.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have hms : (FlockComplete.padsOf T 0 r.val L).mu.size = L.len := by simp [FlockComplete.padsOf]
  have hpM : (FlockComplete.padsOf T 0 r.val L).padMu.size = _root_.Flock.Zk.K_PAD := by
    simp [FlockComplete.padsOf]
  have tH : ∀ k : Fin (2 ^ 64 + 4), fOf (T.h 0 r.val k.val) = cell.1.2.2.1 r k := maskTape_h cell r
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := maskTape_mu cell r
  have tPH : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padH 0 r.val k.val) = cell.1.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPM : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padMu 0 r.val k.val) = cell.1.2.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have hsz : (pd.h ++ pd.padH).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad := by
    rw [Array.size_append, hhs, hpH, hlen]; rfl
  have hszm : (pd.mu ++ pd.padMu).size = (tabZk z.table t).z.nE + 4 + (tabZk z.table t).z.nPad := by
    rw [Array.size_append, hms, hpM, hlen]; rfl
  have hget0 : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → pd.h[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => FlockComplete.padsOf_get T _ _ L k hk h1 h2
  have hget : ∀ k, k < L.len → k ≠ L.hab → k ≠ L.tw → (pd.h ++ pd.padH)[k]! = T.h 0 r.val k :=
    fun k hk h1 h2 => by rw [FlockComplete.get_append_left _ _ (by rw [hhs]; exact hk), hget0 k hk h1 h2]
  have hfaE : L.fa < (tabZk z.table t).z.nE := by omega
  have hfbE : L.fb < (tabZk z.table t).z.nE := by omega
  have hEv : ∀ b : Fin 2, (Claims.ZKMal.Masked.hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show (tabZk z.table t).z.nE + 1 + b.val = _
    rw [hE]
  have hf : ∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.h ++ pd.padH)[Composed.padIdx i]! =
      Composed.padH (nE := (tabZk z.table t).z.nE) ⟨L.fa, hfaE⟩ ⟨L.fb, hfbE⟩ (B.2.2.1 r) i := by
    rintro (k | i)
    · have hk := k.isLt
      show fOf (pd.h ++ pd.padH)[k.val]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl k))
      rw [hget k.val (by omega) (by omega) (by omega)]
      exact tH (Claims.ZKMal.Masked.hEmb hz (.inl k))
    · fin_cases i
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 1]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 0))
        rw [hget ((tabZk z.table t).z.nE + 1) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 2]! = cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 1))
        rw [hget ((tabZk z.table t).z.nE + 2) (by omega) (by omega) (by omega), ← tH, hEv, hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 0]! =
          cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl ⟨L.fa, hfaE⟩)) *
            cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl ⟨L.fb, hfbE⟩))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabZk z.table t).z.nE + 0 = L.hab by omega,
          FlockComplete.padsOf_hab, hget0 L.fa (by omega) (by omega) (by omega),
          hget0 L.fb (by omega) (by omega) (by omega), FlockSoundness.Refine.fOf_mul, tH ⟨L.fa, by omega⟩, tH ⟨L.fb, by omega⟩]
        rfl
      · show fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 3]! =
          cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 0)) * cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inr 1))
        rw [FlockComplete.get_append_left _ _ (by rw [hhs]; omega), show (tabZk z.table t).z.nE + 3 = L.tw by omega,
          FlockComplete.padsOf_tw, hget0 L.tx (by omega) (by omega) (by omega),
          hget0 L.ty (by omega) (by omega) (by omega), FlockSoundness.Refine.fOf_mul, ← tH, ← tH, hEv, hEv]
        rfl
  have hfm : ∀ i : ZK.PadIdx (tabZk z.table t).z.nE, fOf (pd.mu ++ pd.padMu)[Composed.padIdx i]! = B.2.2.2.2.2.1 r i := by
    intro i
    have hi := Composed.padIdx_lt i
    rw [FlockComplete.get_append_left _ _ (by rw [hms]; omega),
      show pd.mu[Composed.padIdx i]! = T.mu 0 r.val (Composed.padIdx i) from Composed.Zerocheck.get_map_range _ (by omega)]
    exact tM (Claims.ZKMal.Masked.padEmb' hz i)
  have hg : ∀ k : Fin (tabZk z.table t).z.nPad, fOf (pd.h ++ pd.padH)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.h.size + k.val by rw [hhs, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpH]; exact hk),
      show pd.padH[k.val]! = T.padH 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPH ⟨k.val, hk⟩
  have hgm : ∀ k : Fin (tabZk z.table t).z.nPad,
      fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
    intro k
    have hk := k.isLt
    rw [show (tabZk z.table t).z.nE + 4 + k.val = pd.mu.size + k.val by rw [hms, hlen],
      FlockComplete.get_append_right _ _ (by rw [hpM]; exact hk),
      show pd.padMu[k.val]! = T.padMu 0 r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tPM ⟨k.val, hk⟩
  exact ⟨hlen, hsz, hszm, hf, hfm, hg, hgm⟩

/-- **Rep `r`'s pads column and salt at tree position `p` at the cell's reading**: the codes of `h ‖ pad_h` and
`μ ‖ pad_μ` of the cell's pads at `X = p + 1`, and `maskTape cell`'s pads salt `p` fitted to 192 bytes. -/
theorem colPAt_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (p : Fin ((tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU)) :
    (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1 r p).1 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).h ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padH)
            p.val) ∧
      (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1 r p).2 =
        fOf (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).mu ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padMu)
            p.val) ∧
      ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
        FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val p.val) := by
  obtain ⟨hlen, hsz, hszm, hf, hfm, hg, hgm⟩ := pads_readZ z cell r
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hpl : Composed.padLenOf z.table t = (tabZk z.table t).z.nE + 4 := hlen
  set T := maskTape cell with hT
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hLy
  set B : ZkView.Base (tabZk z.table t).z (tabZk z.table t).Hi := (readZ z cell).1 with hB
  set pd := FlockComplete.padsOf T 0 r.val L with hpd
  have h1 : (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).1 =
      fOf (_root_.Flock.Zk.codeAt (pd.h ++ pd.padH) p.val) := by
    rw [colPAtZ z c, ZkExec.fOf_codeAt _ p.val _ hsz]
    exact Composed.sum_padCode hpl (pd.h ++ pd.padH) (ZkLink.innerPt p.val) _ _ hf hg
  have h2 : (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).2 =
      fOf (_root_.Flock.Zk.codeAt (pd.mu ++ pd.padMu) p.val) := by
    rw [colPAtZ z c, ZkExec.fOf_codeAt _ p.val _ hszm]
    exact Composed.sum_padCode hpl (pd.mu ++ pd.padMu) (ZkLink.innerPt p.val) _ _ hfm hgm
  have hp : p.val < _root_.Flock.Zk.Q + 2 ^ 64 := by
    have h1 := p.isLt
    have h2 : (tabZk z.table t).z.nQ ≤ _root_.Flock.Zk.Q := hz.nQ
    have h3 : (tabZk z.table t).z.nPU ≤ 2 ^ 64 := hz.nPU
    omega
  have hs : ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
      FlockComplete.fitBytes 192 (T.innerSalt 0 r.val p.val) := by
    show ZkView.saltBytes (cell.2.1.2.1 r (Fin.castLE (Nat.add_le_add hz.nQ hz.nPU) p)) =
      FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty (fun r => Claims.ZKMal.Masked.fAt ByteArray.empty
        (fun p => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.1 r p)) p.val) r.val)
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt, Claims.ZKMal.Masked.fitBytes_of_size (by rw [Claims.ZKMal.Masked.fAt_lt _ _ hp]; exact Claims.ZKMal.Masked.saltBytes_size _),
      Claims.ZKMal.Masked.fAt_lt _ _ hp]
    rfl
  exact ⟨h1, h2, hs⟩

/-- **The model's pads leaf at tree position `p` is the honest prover's** (the deployed `exeOf_pads`, at one table):
`verifyInner`'s leaf of the codes of `h ‖ pad_h` and `μ ‖ pad_μ` of the cell's pads at `X = p + 1`, under
`maskTape cell`'s pads salt `p`, at every coin. -/
theorem padExeZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (p : Fin ((tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU)) :
    ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inr (.inl (r, p)))
        ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
      _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
        ((_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).h ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padH)
            p.val).toBytes ++
        (_root_.Flock.Zk.codeAt ((FlockComplete.padsOf (maskTape cell) 0 r.val
            (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).mu ++
          (FlockComplete.padsOf (maskTape cell) 0 r.val (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)).padMu)
            p.val).toBytes))
        (FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val p.val)) := by
  obtain ⟨h1, h2, hs⟩ := colPAt_readZ z c w cell r p
  show _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
      (_root_.Flock.F128.toBytes (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1 r p).1 ++
        _root_.Flock.F128.toBytes (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) (readZ z cell).1
          r p).2))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p))))) = _
  rw [h1, h2, hs]
  rfl

/-! ## What the source sessions read of the cell's reading -/

/-- **The reading's mask words are the cell's** (the deployed `zOf_ofLayout`): the table the model's view
masks is the model witness of the witness masked from the cell. -/
theorem readMaskZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell)
    (w : Claims.Flock.Wit) :
    Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 = witZk z.table t (maskWZ t w cell) := by
  rw [cellRandZk_eq]
  exact zWith_readZ z w cell

/-- **The reading's pads are the cell's** (read by `srcZk_masked_pad`): rep `r`'s free pad `k < n_E` is
`maskTape`'s pad `h 0 r k` (the deployed `srcE_masked`'s `tH`). -/
theorem readPadsZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (k : Fin ((tabZk z.table t).T (czZk s t z.table c)).tab.nE) :
    (((cellRandZk z c cell).1.2.2.1 r).1 k : 𝔽) = FlockLevel3.GF128.of ((maskTape cell).h 0 r k.val) := by
  have hc : 0 < Claims.Flock.zkTableCap := by decide
  have hz := Claims.ZKMal.Masked.fits_zkTab Claims.ZKMal.Masked.PE z
  have hk : k.val < 2 ^ 64 + 4 :=
    lt_of_lt_of_le k.isLt (le_trans (Claims.ZKMal.Masked.Fits.nE' hz) (by norm_num))
  rw [cellRandZk_eq]
  show cell.1.2.2.1 r (Claims.ZKMal.Masked.hEmb hz (.inl k)) = FlockLevel3.GF128.of
    (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
      ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val)
  rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  simp only [Claims.ZKMal.Masked.fAt, hk, ↓reduceDIte]
  rfl

end FlockArgument.Masked
