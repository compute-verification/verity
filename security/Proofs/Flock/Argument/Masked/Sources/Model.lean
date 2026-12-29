import Proofs.Flock.Argument.Masked.Point
import Proofs.Flock.Claims.ZK.FinPads
import Proofs.Flock.Claims.Complete.ZkTables.MaskFree

/-!
# The cell's reading is the honest prover's tape

The window's cell, read as the table model's randomness (`readZ`), agrees field by field with the honest prover's tape
`maskTape cell`: the mask slot (`readMaskZ`), the pads (`readPadsZ`), the lanes and paddings (`lanePads_readZ`) and the
salts (`salt0_readZ`, `saltHi_readZ`).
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

/-- Level 0 of a `ZkTab`'s `--zk` schedule. -/
abbrev lv0Z (z : ZkHidden.ZkTab t) : _root_.Flock.Level := Claims.ZKMal.Masked.lv0Of z

/-- A `ZkTab`'s table sizes from its level 0. -/
theorem tabZ_z (z : ZkHidden.ZkTab t) :
    (tabZk z.table t).z.nL = 2 ^ (lv0Z z).lanes ∧ (tabZk z.table t).z.L = 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.tpad = z.tPad ∧ z.tPad ≤ 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.nS + (tabZk z.table t).z.nU = 2 ^ (lv0Z z).d ∧
      (lv0Z z).lanes + (lv0Z z).cols + 7 = (tabZk z.table t).S.m :=
  Claims.ZKMal.Masked.tabC_z_any _ z

/-- The cell's reading: the base, the leaves' salts and the ideal seeds. -/
noncomputable abbrev readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) :=
  Claims.ZKMal.Masked.cellRead Claims.ZKMal.Masked.PE z cell

/-- The model's lanes read the witness masked from the cell. -/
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

/-- Table bit `a` of a one-table witness is its trace's. -/
theorem zOf_tracesOf (w : Claims.Flock.Wit) (a : Fin (2 ^ t.m)) :
    _root_.Flock.Readable.zOf 1 w 0 t.m a =
      _root_.Flock.Readable.toZ (FlockComplete.tracesOf #[t] w)[0]!.z[a.val]! := by
  have h0 : (#[t] : Array _root_.Flock.Stmt)[0]! = t := rfl
  rw [FlockComplete.tracesOf, Refine.getElem!_range_map _ (by simp)]
  simp only [FlockComplete.traceOf, h0, Nat.zero_mul, Nat.zero_add]
  rw [Refine.getElem!_range_map _ a.isLt, Array.getD_eq_getD_getElem?, List.getElem?_toArray,
    ← List.getD_eq_getElem?_getD]
  simp [_root_.Flock.Readable.zOf]

/-- The model's lane `l`, column `col`, at the cell's reading is the honest packed table's word `col·2^lanes + l`. -/
theorem lanes_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (l : Fin (tabZk z.table t).z.nL) (col : Fin (tabZk z.table t).z.L) :
    ((tabZk z.table t).T (czZk s t z.table c)).lanes (witZk z.table t w) (readZ z cell).1.1 l col =
      fOf (FlockComplete.packed (trZ t w cell) (stZ t).m)[col.val * 2 ^ (lv0Z z).lanes + l.val]! :=
  (Claims.ZKMal.Masked.lanes_any Claims.ZKMal.Masked.PE z (czZk s t z.table c) (witZk z.table t w) (readZ z cell).1.1
    (trZ t w cell) (fun a => (congrFun (zWith_readZ z w cell) a).trans (zOf_tracesOf (maskWZ t w cell) a)) l col).trans
    (congrArg (fun m => fOf (FlockComplete.packed (trZ t w cell) m)[col.val * 2 ^ (lv0Z z).lanes + l.val]!)
      (stZ_m t).symm)

/-- The cell's lane paddings, extra lanes and their paddings are `maskTape cell`'s. -/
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

/-- The cell's level-0 salt at tree position `p` is `maskTape cell`'s. -/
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
/-- The cell's salts of levels ≥ 1 are `maskTape cell`'s. -/
theorem saltHi_readZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : ExeCell) (r : Fin 2) {l p : ℕ}
    (h : HiAt z.table.sch.levels l p) :
    hiSalt z.table.sch.levels ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r) l p =
      (maskTape cell).salt 0 r.val l p :=
  hiSalt_any PE z (fun _ => cell) ⟨0, by decide⟩ r h

/-- `cellRandZk` is the table's randomness at the cell's reading. -/
theorem cellRandZk_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    cellRandZk z c cell =
      (((tabZk z.table t).T (czZk s t z.table c)).randOf
          (Claims.ZKMal.baseWith ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).1 (readZ z cell).2.1)
          (readZ z cell).2.2,
        Claims.ZKMal.hidOf ((tabZk z.table t).T (czZk s t z.table c)) (readZ z cell).2.1) := rfl

/-- A `ZkTab`'s pads code has `Q ≤ n ≤ 2^63` positions. -/
theorem padN_boundsZ (z : ZkHidden.ZkTab t) :
    _root_.Flock.Zk.Q ≤ Composed.padNOf z.table t ∧ Composed.padNOf z.table t ≤ 2 ^ 63 :=
  Claims.ZKMal.Masked.padN_bounds_any z

/-- Repetition `r`'s pad `k` on `maskTape`'s tape is the cell's. -/
theorem maskTape_h (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).h 0 r.val k.val) = cell.1.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.1 r) k.val) r.val) = _
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt

/-- Repetition `r`'s `μ` entry `k` on `maskTape`'s tape is the cell's. -/
theorem maskTape_mu (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    fOf ((maskTape cell).mu 0 r.val k.val) = cell.1.2.2.2.2.2.1 r k := by
  show fOf (Claims.ZKMal.Masked.fAt 0 (fun r => Claims.ZKMal.Masked.fAt 0
    ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).1.2.2.2.2.2.1 r) k.val) r.val) = _
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ r.isLt]
  exact Claims.ZKMal.Masked.fAt_lt _ _ k.isLt

/-- The cell's pads are `maskTape cell`'s, entry by entry, at repetition `r` and the pad layout. -/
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
        fOf (pd.mu ++ pd.padMu)[(tabZk z.table t).z.nE + 4 + k.val]! = B.2.2.2.2.1 r k :=
  Claims.ZKMal.Masked.pads_any _ z (fun _ => cell) _ ⟨0, by decide⟩ r

/-- Repetition `r`'s pads column at tree position `p` holds the codes of the cell's pads at `X = p + 1`, and its salt is
`maskTape cell`'s pads salt `p`. -/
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
        FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val p.val) :=
  Claims.ZKMal.Masked.padsColumn_any _ z (fun _ => cell) _ ⟨0, by decide⟩ (czZk s t z.table c) (witZk z.table t w) r p

/-- The model's pads leaf at tree position `p` is the honest prover's, at every coin. -/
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

/-- The table the model's view masks is the model witness of the witness masked from the cell. -/
theorem readMaskZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell)
    (w : Claims.Flock.Wit) :
    Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 = witZk z.table t (maskWZ t w cell) := by
  rw [cellRandZk_eq]
  exact zWith_readZ z w cell

/-- Repetition `r`'s free pad `k < n_E` is `maskTape`'s pad `h 0 r k`. -/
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
