import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Claims.ZK.Round0
import Proofs.Flock.Claims.ZK.ExeLayout
import Proofs.Flock.Claims.ZK.Round1Root
import Proofs.Flock.Claims.Complete.ZkTables.MaskFree

/-!
# The commitments from the source's leaves, at our table (`SrcCommitZ`)

The model's output at Core's coins and the window's cell keeps its pre-final leaves whole, admitted or not
(`cutZk_leaves0`, `cutZk_leavesP`), and those leaves are the executable's leaves of the model's columns under the
cell's salts (`Masked.viewPre_viewExe`). The cell's reading (`cellRandZk`, the deployed `TapeLayout.exe`'s at one table)
agrees field by field with the honest prover's tape `maskTape cell` (`agreesZ`): the mask slot (the model's lanes read
the witness masked from the cell, `zWith_cellRandZk`), the lane paddings, the extra lanes and their paddings, and the
level-0 salts. So level 0's leaf at each tree position is the honest prover's (`leaf0Z`), and its tree from those leaves
is the honest commitment but its rows and salts (`srcCommitZE`). The deployed counterparts, stated at a deployed
message, are `Claims.ZKMal.Masked.agrees0_exe`, `exeOf_inl` and `simCommit`.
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

/-! ## The model's output keeps its leaves -/

/-- **The model's output as a cut**: the view with every guarded message sent at an admitted coin, the abort else. -/
noncomputable def cutZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk z.table t).T (czZk s t z.table c)).tab.Cut :=
  match oZk s t z c w cell with
  | .inl v => Claims.ZKMal.Masked.viewCut v
  | .inr cut => cut

/-- **The source's level-0 leaves are the model's cut's**, by tree position. -/
theorem srcZk_leaf0 (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (srcZk s t z c w cell 0).leaf0 = leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) := by
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o <;> rfl

/-- **The source's pads leaves are the model's cut's**, by tree position. -/
theorem srcZk_padLeaf (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).padLeaf = padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r := by
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o with
  | inl v =>
    show ((tabSrcViewC z.table t _ v 0).rep r.val).padLeaf = _
    unfold tabSrcViewC tabSrcCutC
    rw [ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt, ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt]
    simp only [repSrcC, Fin.eta]
  | inr cut =>
    show ((tabSrcCutC z.table t _ cut 0).rep r.val).padLeaf = _
    unfold tabSrcCutC
    rw [ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt]
    simp only [repSrcC, Fin.eta]

/-- **The model's cut keeps the real view's leaves**, admitted or not (`viewCut`, `Table.cut` keep `leaves0` and
`leavesP` whole). -/
theorem cutZk_leaves (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (cutZk s t z c w cell).leaves0 =
        (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
          (cellRandZk z c cell).2).leaves0 ∧
      (cutZk s t z c w cell).leavesP =
        (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
          (cellRandZk z c cell).2).leavesP := by
  unfold cutZk oZk outExe
  by_cases hA : (tabZk z.table t).Admits (czZk s t z.table c)
  · rw [ite_eq_left hA]
    exact ⟨rfl, rfl⟩
  · rw [ite_eq_right hA]
    exact ⟨rfl, rfl⟩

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

/-! ## Level 0's leaves -/

/-- `cellRandZk` is the table's randomness at the cell's reading (`tabRand`). -/
theorem cellRandZk_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    cellRandZk z c cell =
      (((tabZk z.table t).T (czZk s t z.table c)).randOf
          (Claims.ZKMal.baseWith ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).1 (readZ z cell).2.1)
          (readZ z cell).2.2,
        Claims.ZKMal.hidOf ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).2.1) := rfl

/-- **The real view's leaves at the cell's reading** are the executable's leaves (`Masked.viewPre_viewExe`). -/
theorem viewExe_leaves (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) :
    (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
        (cellRandZk z c cell).2).leaves0 =
      (((tabZk z.table t).T (czZk s t z.table c)).preWith (witZk z.table t w) (readZ z cell).1
        fun p => ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 p
          ((readZ z cell).2.1 p)).leaves0 ∧
    (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w) (cellRandZk z c cell).1
        (cellRandZk z c cell).2).leavesP =
      (((tabZk z.table t).T (czZk s t z.table c)).preWith (witZk z.table t w) (readZ z cell).1
        fun p => ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 p
          ((readZ z cell).2.1 p)).leavesP := by
  rw [cellRandZk_eq]
  have h := Claims.ZKMal.viewPre_viewExe ((tabZk z.table t).T (czZk s t z.table c)) (witZk z.table t w)
    (readZ z cell).1 (readZ z cell).2.1 (readZ z cell).2.2
  exact ⟨congrArg (·.leaves0) h, congrArg (·.leavesP) h⟩

/-- **The model's level-0 leaf at tree position `q`** is the executable's leaf of the model's column there, under the
cell's salt there (`Masked.viewPre_viewExe`). -/
theorem leafAtC_cutZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {q : ℕ} (hq : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU) :
    leafAtC z.table t (czZk s t z.table c) (cutZk s t z c w cell) q =
      ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl ⟨q, hq⟩)
        ((readZ z cell).2.1 (.inl ⟨q, hq⟩)) := by
  set T := (tabZk z.table t).T (czZk s t z.table c)
  have hL : (cutZk s t z c w cell).leaves0 =
      (fun a => T.exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl (T.s0 (.inl a)))
          ((readZ z cell).2.1 (.inl (T.s0 (.inl a)))),
        fun u => T.exeLeaf (witZk z.table t w) (readZ z cell).1 (.inl (T.s0 (.inr u)))
          ((readZ z cell).2.1 (.inl (T.s0 (.inr u))))) :=
    (cutZk_leaves z c w cell).1.trans (viewExe_leaves z c w cell).1
  unfold leafAtC
  rw [dite_eq_left_of_eq_true (eq_true hq), hL]
  rcases h : T.s0.symm ⟨q, hq⟩ with a | u
  · have e : T.s0 (.inl a) = ⟨q, hq⟩ := by rw [← h, Equiv.apply_symm_apply]
    simp only [e]
  · have e : T.s0 (.inr u) = ⟨q, hq⟩ := by rw [← h, Equiv.apply_symm_apply]
    simp only [e]

/-- **The model's level-0 leaf at tree position `q` is the honest prover's** (the deployed `exeOf_inl`, at one table):
`hm96-sha512/v1`'s leaf of `encodeRowsZk`'s row `q` of the honest packed table under `maskTape cell`'s level-0 salt
`q`, at every coin. -/
theorem leaf0Z (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {q : ℕ} (hq : q < 2 ^ (lv0Z z).d) :
    (srcZk s t z c w cell 0).leaf0 q =
      _root_.Flock.MerkleScheme.hm96Sha512.leaf
        (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[q]!
        (FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q)) := by
  obtain ⟨hnL, hL, htp, ht, hd, -⟩ := tabZ_z z
  obtain ⟨hs1, hs2, hcols⟩ := tabSizesZ z
  have hq' : q < (tabZk z.table t).z.nS + (tabZk z.table t).z.nU := by rw [hd]; exact hq
  obtain ⟨hpad, hext, hextPad⟩ := lanePads_readZ z cell
  rw [srcZk_leaf0, leafAtC_cutZk z c w cell hq']
  show _root_.Flock.MerkleScheme.hm96Sha512.leaf
      (ZkView.row0 (((tabZk z.table t).T (czZk s t z.table c)).col0At (witZk z.table t w) (readZ z cell).1 ⟨q, hq'⟩))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inl ⟨q, hq'⟩))) = _
  rw [show ((tabZk z.table t).T (czZk s t z.table c)).col0At (witZk z.table t w) (readZ z cell).1 ⟨q, hq'⟩ =
      Composed.colAt ((tabZk z.table t).T (czZk s t z.table c)) z.table.sch.level₀.logCols (witZk z.table t w)
        (readZ z cell).1 q from Composed.coinedOf_col0At _ z.table t _ hs1 hs2 _ _ _,
    salt0_readZ z cell ⟨q, hq'⟩, hcols]
  congr 1
  refine FlockComplete.row0_eq_encodeRowsZk (lv0Z z) _ _ _ _ hq hnL hL htp ht _ (fun l => ?_) (fun r i => ?_)
  · show ∑ col, ((tabZk z.table t).T (czZk s t z.table c)).lanes (witZk z.table t w) (readZ z cell).1.1 l col * Composed.eAt (lv0Z z).cols q col +
      ∑ k, (readZ z cell).1.2.1.1 l k * Composed.gAt (lv0Z z).cols q k = _
    simp only [lanes_readZ, hpad]
  · show ∑ col, (readZ z cell).1.2.1.2.1 r i col * Composed.eAt (lv0Z z).cols q col +
      ∑ k, (readZ z cell).1.2.1.2.2 r i k * Composed.gAt (lv0Z z).cols q k = _
    simp only [hext, hextPad]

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
  set T := maskTape cell with hT
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hLy
  set B : ZkView.Base (tabZk z.table t).z (tabZk z.table t).Hi := (readZ z cell).1 with hB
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
  have tH : ∀ k : Fin (2 ^ 64 + 4), fOf (T.h 0 r.val k.val) = cell.1.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tM : ∀ k : Fin (2 ^ 64 + 4), fOf (T.mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := fun k => by
    show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
    rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPH : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padH 0 r.val k.val) = cell.1.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have tPM : ∀ k : Fin _root_.Flock.Zk.K_PAD, fOf (T.padMu 0 r.val k.val) = cell.1.2.2.2.2.1 r k :=
    fun k => by
      show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0 ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.1 r) k.val) r.val) = _
      rw [Claims.ZKMal.Masked.cellAt_lt (fun _ => cell) hc, Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]; exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt
  have hpl : Composed.padLenOf z.table t = (tabZk z.table t).z.nE + 4 := hlen
  set pd := FlockComplete.padsOf T 0 r.val L with hpd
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
  show _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
      (_root_.Flock.F128.toBytes (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).1 ++
        _root_.Flock.F128.toBytes (((tabZk z.table t).T (czZk s t z.table c)).colPAt (witZk z.table t w) B r p).2))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p))))) = _
  rw [h1, h2, hs]
  rfl

/-- **The model's pads leaf at tree position `q`** is the executable's leaf of the model's pads column there, under the
cell's salt there (`Masked.viewPre_viewExe`). -/
theorem padLeafC_cutZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {q : ℕ}
    (hq : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU) :
    padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r q =
      ((tabZk z.table t).T (czZk s t z.table c)).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inr (.inl (r, ⟨q, hq⟩)))
        ((readZ z cell).2.1 (.inr (.inl (r, ⟨q, hq⟩)))) := by
  unfold padLeafC
  rw [dite_eq_left_of_eq_true (eq_true hq), (cutZk_leaves z c w cell).2, (viewExe_leaves z c w cell).2]
  rcases h : (((tabZk z.table t).T (czZk s t z.table c)).sP r).symm ⟨q, hq⟩ with a | u
  · have e : ((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a) = ⟨q, hq⟩ := by
      rw [← h, Equiv.apply_symm_apply]
    simp only [ZkView.Coined.preWith, e]
  · have e : ((tabZk z.table t).T (czZk s t z.table c)).sP r (.inr u) = ⟨q, hq⟩ := by
      rw [← h, Equiv.apply_symm_apply]
    simp only [ZkView.Coined.preWith, e]

/-! ## The trees from the leaves -/

section Trees

open _root_.Flock FlockComplete

/- `commit0Cut_eqZ`, `padsTreeCut_eqZ` and the three lemmas before them are the deployed `SimCommit` module's private
`commit0Cut_eq`, `padsTreeCut_eq`, `hm96Ops_leaf`, `ofSha512_sha512` and `leafWith_ofSha512`, which no other module can
import. -/

/-- `hm96-sha512/v1`'s leaf through SHA-512 is a pure value of `PS`. -/
theorem hm96Ops_leafZ (row : Array F128) (salt : ByteArray) :
    (MerkleScheme.hm96Sha512.opsWith (Hashes.ofSha512 Sha512.hash : Hashes PS)).leaf row salt =
      pure (MerkleScheme.hm96Sha512.leaf row salt) := rfl

theorem ofSha512_sha512Z (b : ByteArray) :
    (Hashes.ofSha512 Sha512.hash : Hashes PS).sha512 b = pure (Sha512.hash b) := rfl

theorem leafWith_ofSha512Z (x salt : ByteArray) :
    Hm96.Default512.leafWith (Hashes.ofSha512 Sha512.hash : Hashes PS) x salt = pure (Hm96.Default512.leaf x salt) :=
  rfl

/-- **Level 0's tree from its leaves is the prover's** but its rows and salts: where the source's leaf at each tree
position is `hm96-sha512/v1`'s leaf of row `q` under salt `q`, and its rows and salts are empty. -/
theorem commit0Cut_eqZ (lv : Level) (src : TabSrc) (rows : Array (Array F128)) (salt : ℕ → ByteArray)
    (hsz : rows.size = 2 ^ lv.d)
    (hleaf : ∀ q < 2 ^ lv.d, src.leaf0 q = MerkleScheme.hm96Sha512.leaf rows[q]! (fitBytes 192 (salt q)))
    (hrow : ∀ q, src.row0 q = #[]) (hsalt : ∀ q, src.salt0 q = ByteArray.empty) :
    commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) MerkleScheme.hm96Sha512 lv src =
      eraseC <$> commitRowsP (Hashes.ofSha512 Sha512.hash) MerkleScheme.hm96Sha512 lv rows salt := by
  have hL : (Array.range (2 ^ lv.d)).map src.leaf0 = (Array.range (2 ^ lv.d)).map fun q =>
      MerkleScheme.hm96Sha512.leaf rows[q]!
        ((Array.range (2 ^ lv.d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (salt q))[q]! :=
    Array.map_inj_left.2 fun q hq => by
      rw [hleaf q (Array.mem_range.1 hq), FlockSoundness.Refine.getElem!_range_map _ (Array.mem_range.1 hq)]
      rfl
  have hR : (Array.range (2 ^ lv.d)).map src.row0 = rows.map fun _ => #[] :=
    Array.ext (by simp [hsz]) fun i _ _ => by simp [hrow]
  have hS : (Array.range (2 ^ lv.d)).map src.salt0 =
      ((Array.range (2 ^ lv.d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (salt q)).map
        fun _ => ByteArray.empty :=
    Array.ext (by simp) fun i _ _ => by simp [hsalt]
  unfold commit0Cut commitRowsP
  simp only [hm96Ops_leafZ, Array.mapM_pure, pure_bind, _root_.map_bind, map_pure, hL, hR, hS]
  refine _root_.bind_congr fun _ => ?_
  rfl

/-- **A rep's pads tree from its leaves is the prover's** but its columns and salts: where the source's pads leaf at
each of the `n` tree positions is the leaf of the codes of `h ‖ pad_h` and `μ ‖ pad_μ` there under salt `j`, and its
columns and salts are zero and empty. -/
theorem padsTreeCut_eqZ (src : RepSrc) (p : PadsZk) (salt : ℕ → ByteArray) {n : ℕ}
    (hn : n = (p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)
    (hleaf : ∀ j < n, src.padLeaf j = Hm96.Default512.leaf (Sha512.hash ((Zk.codeAt (p.h ++ p.padH) j).toBytes ++
      (Zk.codeAt (p.mu ++ p.padMu) j).toBytes)) (fitBytes 192 (salt j)))
    (hch : ∀ j, src.ch j = 0) (hcm : ∀ j, src.cm j = 0) (hps : ∀ j, src.padSalt j = ByteArray.empty) :
    padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n src =
      eraseIC <$> innerCommitP (Hashes.ofSha512 Sha512.hash) p salt := by
  subst hn
  have hL : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.padLeaf =
      (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map fun j =>
        Hm96.Default512.leaf (Sha512.hash
          (((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
              (Zk.codeAt (p.h ++ p.padH)))[j]!.toBytes ++
            ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
              (Zk.codeAt (p.mu ++ p.padMu)))[j]!.toBytes))
          ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
            fun j => fitBytes 192 (salt j))[j]! :=
    Array.map_inj_left.2 fun j hj => by
      have hj' := Array.mem_range.1 hj
      rw [hleaf j hj', FlockSoundness.Refine.getElem!_range_map _ hj', FlockSoundness.Refine.getElem!_range_map _ hj',
        FlockSoundness.Refine.getElem!_range_map _ hj']
  have hC : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.ch =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        (Zk.codeAt (p.h ++ p.padH))).map fun _ => 0 :=
    Array.ext (by simp) fun i _ _ => by simp [hch]
  have hM : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.cm =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        (Zk.codeAt (p.mu ++ p.padMu))).map fun _ => 0 :=
    Array.ext (by simp) fun i _ _ => by simp [hcm]
  have hP : (Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map src.padSalt =
      ((Array.range ((p.h ++ p.padH).size.nextPowerOfTwo * 2 ^ Zk.INNER_LOG_INV_RATE)).map
        fun j => fitBytes 192 (salt j)).map fun _ => ByteArray.empty :=
    Array.ext (by simp) fun i _ _ => by simp [hps]
  unfold padsTreeCut innerCommitP
  simp only [ofSha512_sha512Z, leafWith_ofSha512Z, pure_bind, Array.mapM_pure, _root_.map_bind, map_pure, hL, hC, hM, hP]
  refine _root_.bind_congr fun _ => ?_
  rfl


/-- **A commitment from a source, its rows and salts erased, is the commitment from the source with no rows and salts.** -/
theorem eraseC_commit0Cut (ms : MerkleScheme) (lv : Level) (src : TabSrc) :
    eraseC <$> commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) ms lv src =
      commit0Cut (Hashes.ofSha512 Sha512.hash : Hashes PS) ms lv
        { src with row0 := fun _ => #[], salt0 := fun _ => ByteArray.empty } := by
  unfold commit0Cut
  dsimp only
  rw [_root_.map_bind]
  refine _root_.bind_congr fun _ => ?_
  rw [map_pure]
  simp only [eraseC, Array.map_map]
  rfl

/-- **A pads commitment from a source, its columns and salts erased, is the commitment from the source with none.** -/
theorem eraseIC_padsTreeCut (n : ℕ) (src : RepSrc) :
    eraseIC <$> padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n src =
      padsTreeCut (Hashes.ofSha512 Sha512.hash : Hashes PS) n
        { src with ch := fun _ => 0, cm := fun _ => 0, padSalt := fun _ => ByteArray.empty } := by
  unfold padsTreeCut
  dsimp only
  rw [_root_.map_bind]
  refine _root_.bind_congr fun _ => ?_
  rw [map_pure]
  simp only [eraseIC, Array.map_map]
  rfl

end Trees

/-! ## `SrcCommitZ` -/

/-- **The headline's table commits with `hm96-sha512/v1`.** -/
theorem merkle_ctxZ (hc : CtxZ s t) : (stZ t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
  obtain ⟨p, sample, h, hT, hcnt, hs⟩ := hc
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
  have hl : (Verity.Flock.Masked.tags s.profile.files).merkleLeaf = "hm96-sha512/v1" := hT.leaf
  rw [stZ_setup]
  exact FlockSoundness.Discharge.Hidden.setupHidden_hm96 hl hst

/-- **The commitments from the source's leaves, but what only the final message reads** (`SrcCommitZ` with each side
erased): level 0's commitment from the source's leaves by tree position and the honest prover's (`commitPZk`) agree but
their rows and salts, and repetition `r`'s pads commitment from the source's pads leaves and the honest prover's
(`innerCommitP`) agree but their columns and salts, from any bodies. At an admitted coin the source is the view, whose
rows, salts and columns are the opened ones, so `SrcCommitZ` as stated, with the source's side unerased, holds only at
refused coins. -/
def SrcCommitZE (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (l : Array Hash.Msg),
    (FlockComplete.eraseC <$> FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) (srcZk s t z c w cell 0)).go l =
      (FlockComplete.eraseC <$> FlockComplete.commitPZk Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0)
        ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 0 0)).go l ∧
    ∀ r : Fin 2,
      (FlockComplete.eraseIC <$> FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE
          (((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE)
          ((srcZk s t z c w cell 0).rep r.val)).go l =
        (FlockComplete.eraseIC <$> FlockComplete.innerCommitP Claims.ZKMal.Masked.hsE (padsZ t z cell r.val)
          ((maskTape cell).innerSalt 0 r.val)).go l

/-- **`SrcCommitZE`**: the source's leaves are the honest prover's (`leaf0Z`, `padExeZ`), and a tree is a function
of its leaves (`commit0Cut_eqZ`, `padsTreeCut_eqZ`). -/
theorem srcCommitZE (z : ZkHidden.ZkTab t) : SrcCommitZE s t z := by
  intro hc w _ c cell l
  have hms := merkle_ctxZ hc
  have hm : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  have hk : (stZ t).kLog = t.c.kLog := by rw [stZ_setup]; rfl
  refine ⟨?_, fun r => ?_⟩
  · congr 1
    rw [eraseC_commit0Cut, hms]
    unfold FlockComplete.commitPZk
    obtain ⟨-, -, -, -, hd, -⟩ := tabZ_z z
    refine commit0Cut_eqZ _ _ _ _ (by simp [FlockComplete.encodeRowsZk]) (fun q hq => ?_) (fun _ => rfl)
      (fun _ => rfl)
    exact leaf0Z z c w cell hq
  · congr 1
    rw [eraseIC_padsTreeCut]
    have hpH : (padsZ t z cell r.val).padH.size = _root_.Flock.Zk.K_PAD := by
      simp [padsZ, FlockComplete.padsOf]
    have hNq : (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU = Composed.padNOf z.table t := by
      have e1 : (tabZk z.table t).z.nQ = _root_.Flock.Zk.Q := rfl
      have e2 : (tabZk z.table t).z.nPU = Composed.padNOf z.table t - _root_.Flock.Zk.Q := rfl
      have := (padN_boundsZ z).1
      omega
    have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := by
      unfold layZ
      rw [hm, hk]
    refine padsTreeCut_eqZ _ _ _ (by rw [Array.size_append, FlockComplete.padsOf_size, hpH])
      (fun q hq => ?_) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl)
    have hq' : q < (tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU := by
      rw [hNq]
      rw [hlay] at hq
      exact hq
    show ((srcZk s t z c w cell 0).rep r.val).padLeaf q = _
    rw [srcZk_padLeaf, padLeafC_cutZk z c w cell r hq', padExeZ z c w cell r ⟨q, hq'⟩]
    simp only [padsZ, hlay]

/-! ## What the source sessions read of the cell's reading -/

/-- **The reading's mask words are the cell's** (`ReadMaskZ` of `Masked/Sources/Piop.lean`): the table the model's view
masks is the model witness of the witness masked from the cell. -/
theorem readMaskZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell)
    (w : Claims.Flock.Wit) :
    Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 = witZk z.table t (maskWZ t w cell) := by
  rw [cellRandZk_eq]
  exact zWith_readZ z w cell

/-- **The reading's pads are the cell's** (`ReadPadsZ` of `Masked/Sources/Piop.lean`): rep `r`'s free pad `k < n_E` is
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
