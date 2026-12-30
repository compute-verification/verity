module

public import Proofs.Constructions.Flock.Masked.Point
public import Proofs.Flock.Claims.ZK.FinPads
public import Proofs.Flock.Claims.Complete.ZkTables.MaskFree

/-!
# The cell's reading is the honest prover's tape

The window's cell, read as the table model's randomness (`readZ`), agrees field by field with the honest prover's tape
`maskTape cell`: the mask slot (`readMaskZ`), the pads (`readPadsZ`), the lanes and paddings (`lanePads_readZ`) and the
salts (`salt0_readZ`, `saltHi_readZ`).
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}
variable (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell)

/-- Level 0 of a `ZkTab`'s `--zk` schedule. -/
abbrev lv0Z (z : ZkHidden.ZkTab t) : _root_.Flock.Level := Claims.ZKMal.Masked.lv0Of z

/-- A `ZkTab`'s table sizes from its level 0. -/
theorem tabZ_z : (tabZk z.table t).z.nL = 2 ^ (lv0Z z).lanes ∧ (tabZk z.table t).z.L = 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.tpad = z.tPad ∧ z.tPad ≤ 2 ^ (lv0Z z).cols ∧
      (tabZk z.table t).z.nS + (tabZk z.table t).z.nU = 2 ^ (lv0Z z).d ∧
      (lv0Z z).lanes + (lv0Z z).cols + 7 = (tabZk z.table t).S.m :=
  Claims.ZKMal.Masked.tabC_z_any _ z

/-- The cell's reading: the base, the leaves' salts and the ideal seeds. -/
noncomputable abbrev readZ (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell) :=
  Claims.ZKMal.Masked.cellRead Claims.ZKMal.Masked.PE z cell

/-- The model's lanes read the witness masked from the cell. -/
theorem zWith_readZ :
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

/-- The table commits with `hm96-sha512/v1`. -/
theorem merkleZ (hc : CtxZ s t) : t.merkle = _root_.Flock.MerkleScheme.hm96Sha512 :=
  HiddenExec.setupHidden_hm96 hc.tags.leaf hc.hidden

/-- The extra claims at the link's points are one per region and link point. -/
theorem extras_size {ω : Live s} {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    extras.size = s.spec.points * t.regions.size := by
  rw [stZ_setup] at he
  rw [FlockDeploy.extraClaims_size he, Nat.mul_comm]
  simp [ptsLZ]

/-- A repetition's PIOP takes `piopRoundsZk` rounds at the statement's extra claims. -/
theorem piopZk_roundsZ (z : ZkHidden.ZkTab t) {ω : Live s} {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    FlockComplete.piopZk (stZ t) extras = FlockComplete.piopRoundsZk s.spec t := by
  obtain ⟨h25, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hk6 := z.wf.1.hk6
  rw [stZ_setup]
  exact FlockComplete.ZkTables.piopZk_ofCircuit (by omega) (by omega) (extras_size he)

/-- Table bit `a` of a one-table witness is its trace's. -/
theorem zOf_tracesOf (a : Fin (2 ^ t.m)) : _root_.Flock.Readable.zOf 1 w 0 t.m a =
      _root_.Flock.Readable.toZ (FlockComplete.tracesOf #[t] w)[0]!.z[a.val]! := by
  have h0 : (#[t] : Array _root_.Flock.Stmt)[0]! = t := rfl
  rw [FlockComplete.tracesOf, Refine.getElem!_range_map _ (by simp)]
  simp only [FlockComplete.traceOf, h0, Nat.zero_mul, Nat.zero_add]
  rw [Refine.getElem!_range_map _ a.isLt, Array.getD_eq_getD_getElem?, List.getElem?_toArray,
    ← List.getD_eq_getElem?_getD]
  simp [_root_.Flock.Readable.zOf]

/-- The model's lane `l`, column `col`, at the cell's reading is the honest packed table's word `col·2^lanes + l`. -/
theorem lanes_readZ (l : Fin (tabZk z.table t).z.nL) (col : Fin (tabZk z.table t).z.L) :
    (tabCZ s t z c).lanes (witZk z.table t w) (readZ z cell).1.1 l col =
      fOf (FlockComplete.packed (trZ t w cell) (stZ t).m)[col.val * 2 ^ (lv0Z z).lanes + l.val]! :=
  (Claims.ZKMal.Masked.lanes_any Claims.ZKMal.Masked.PE z (czZk s t z.table c) (witZk z.table t w) (readZ z cell).1.1
    (trZ t w cell) (fun a => (congrFun (zWith_readZ z w cell) a).trans (zOf_tracesOf (maskWZ t w cell) a)) l col).trans
    (congrArg (fun m => fOf (FlockComplete.packed (trZ t w cell) m)[col.val * 2 ^ (lv0Z z).lanes + l.val]!)
      (stZ_m t).symm)

/-- The cell's lane paddings, extra lanes and their paddings are `maskTape cell`'s. -/
theorem lanePads_readZ :
    (∀ (l : Fin (tabZk z.table t).z.nL) (k : Fin (tabZk z.table t).z.tpad),
      (readZ z cell).1.2.1.1 l k = fOf ((maskTape cell).lanePad 0 l.val k.val)) ∧
    (∀ (r i : Fin 2) (col : Fin (tabZk z.table t).z.L),
      (readZ z cell).1.2.1.2.1 r i col = fOf ((maskTape cell).extra 0 (2 * r.val + i.val) col.val)) ∧
    (∀ (r i : Fin 2) (k : Fin (tabZk z.table t).z.tpad),
      (readZ z cell).1.2.1.2.2 r i k =
        fOf ((maskTape cell).lanePad 0 (2 ^ (lv0Z z).lanes + (2 * r.val + i.val)) k.val)) :=
  Claims.ZKMal.Masked.lanePads_any _ z _ (fun _ => cell) ⟨0, by decide⟩

/-- The cell's level-0 salt at tree position `p` is `maskTape cell`'s. -/
theorem salt0_readZ (p : Fin ((tabZk z.table t).z.nS + (tabZk z.table t).z.nU)) :
    ZkView.saltBytes ((readZ z cell).2.1 (.inl p)) = FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 p.val) :=
  Claims.ZKMal.Masked.salt0_any _ z _ (fun _ => cell) ⟨0, by decide⟩ p

open Claims.ZKMal.Masked in
/-- The cell's salts of levels ≥ 1 are `maskTape cell`'s. -/
theorem saltHi_readZ (cell : ExeCell) (r : Fin 2) {l p : ℕ} (h : HiAt z.table.sch.levels l p) :
    hiSalt z.table.sch.levels ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r) l p =
      (maskTape cell).salt 0 r.val l p :=
  hiSalt_any PE z (fun _ => cell) ⟨0, by decide⟩ r h

/-- `cellRandZk` is the table's randomness at the cell's reading. -/
theorem cellRandZk_eq : cellRandZk z c cell =
      ((tabCZ s t z c).randOf
          (Claims.ZKMal.baseWith (tabCZ s t z c) (readZ z cell).1 (readZ z cell).2.1)
          (readZ z cell).2.2,
        Claims.ZKMal.hidOf (tabCZ s t z c) (readZ z cell).2.1) := rfl

/-- The one table's pad layout is the model's. -/
theorem layZ_eq (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : layZ t z = Composed.layOf z.table t := by
  rw [layZ, stZ_setup]
  rfl

/-- The model's pads leaf of repetition `r` at tree position `p` is the honest prover's, at every coin: the codes of the
cell's pads at `X = p + 1`, under `maskTape cell`'s pads salt `p`. -/
theorem padExeZ (r : Fin 2) (p : Fin ((tabZk z.table t).z.nQ + (tabZk z.table t).z.nPU)) :
    (tabCZ s t z c).exeLeaf (witZk z.table t w) (readZ z cell).1 (.inr (.inl (r, p)))
        ((readZ z cell).2.1 (.inr (.inl (r, p)))) =
      _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
        ((_root_.Flock.Zk.codeAt ((padsZ t z cell r.val).h ++ (padsZ t z cell r.val).padH) p.val).toBytes ++
          (_root_.Flock.Zk.codeAt ((padsZ t z cell r.val).mu ++ (padsZ t z cell r.val).padMu) p.val).toBytes))
        (FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val p.val)) := by
  obtain ⟨h1, h2, hs⟩ := Claims.ZKMal.Masked.padsColumn_any _ z (fun _ => cell) _ ⟨0, by decide⟩ (czZk s t z.table c)
    (witZk z.table t w) r p
  show _root_.Flock.Hm96.Default512.leaf (_root_.Flock.Sha512.hash
      (_root_.Flock.F128.toBytes ((tabCZ s t z c).colPAt (witZk z.table t w) (readZ z cell).1 r p).1 ++
        _root_.Flock.F128.toBytes ((tabCZ s t z c).colPAt (witZk z.table t w) (readZ z cell).1 r p).2))
      (ZkView.saltBytes ((readZ z cell).2.1 (.inr (.inl (r, p))))) = _
  rw [h1, h2, hs, padsZ, layZ_eq]
  rfl

/-- The table the model's view masks is the model witness of the witness masked from the cell. -/
theorem readMaskZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell)
    (w : Claims.Flock.Wit) :
    Composed.zWith t (witZk z.table t w) (cellRandZk z c cell).1.1 = witZk z.table t (maskWZ t w cell) := by
  rw [cellRandZk_eq]
  exact zWith_readZ z w cell

/-- Repetition `r`'s free pad `k < n_E` is `maskTape`'s pad `h 0 r k`. -/
theorem readPadsZ (r : Fin 2) (k : Fin (tabCZ s t z c).tab.nE) :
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

/-! ## The source is read off the model's cut -/

/-- The model's view at the model witness and the cell's reading. -/
noncomputable abbrev vZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : (tabCZ s t z c).tab.View :=
  (tabCZ s t z c).viewExe (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2

/-- The model's output as a cut: the view with every guarded message sent at an admitted coin, the abort else. -/
noncomputable def cutZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : (tabCZ s t z c).tab.Cut :=
  match oZk s t z c w cell with
  | .inl v => Claims.ZKMal.Masked.viewCut v
  | .inr cut => cut

section Cut

variable (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell)

/-- What holds of the whole view and, at a refused coin, of its sent prefix holds of the model's cut. -/
theorem cutZk_cases (P : (tabCZ s t z c).tab.Cut → Prop) (whole : P (Claims.ZKMal.Masked.viewCut (vZk s t z c w cell)))
    (stopped : P ((tabCZ s t z c).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c)) (vZk s t z c w cell))) :
    P (cutZk s t z c w cell) := by
  unfold cutZk oZk outExe
  by_cases hA : (tabZk z.table t).Admits (czZk s t z.table c)
  · rw [ite_eq_left hA]
    exact whole
  · rw [ite_eq_right hA]
    exact stopped

/-- The model's cut is the whole view but for the messages a check guards. -/
theorem cutZk_kept : ∃ sHat y1 lig Y1, cutZk s t z c w cell =
    { Claims.ZKMal.Masked.viewCut (vZk s t z c w cell) with sHat := sHat, y1 := y1, lig := lig, Y1 := Y1 } :=
  cutZk_cases z c w cell (fun cut => ∃ sHat y1 lig Y1, cut = { Claims.ZKMal.Masked.viewCut (vZk s t z c w cell) with
    sHat := sHat, y1 := y1, lig := lig, Y1 := Y1 }) ⟨_, _, _, _, rfl⟩ ⟨_, _, _, _, rfl⟩

/-- What a repetition's messages before the last read of the source is read off the model's cut. -/
theorem srcZk_rep (r : Fin 2) {α : Type} (f : FlockComplete.RepSrc → α)
    (hf : ∀ src τ ys ch cm ps, f { src with tau := τ, tauSalt := ys, ch := ch, cm := cm, padSalt := ps } = f src) :
    f ((srcZk s t z c w cell 0).rep r.val) = f (repSrcC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r) := by
  have read (cut : (tabCZ s t z c).tab.Cut) :
      (tabSrcCutC z.table t (czZk s t z.table c) cut 0).rep r.val = repSrcC z.table t (czZk s t z.table c) cut r := by
    unfold tabSrcCutC
    rw [ite_eq_left rfl]
    exact dite_eq_left r.isLt
  unfold srcZk cutZk
  generalize oZk s t z c w cell = o
  cases o with
  | inl v =>
    refine Eq.trans ?_ (congrArg f (read _))
    show f ((tabSrcViewC z.table t _ v 0).rep r.val) = _
    unfold tabSrcViewC
    rw [ite_eq_left rfl]
    dsimp only
    rw [dite_eq_left r.isLt]
    exact hf _ _ _ _ _ _
  | inr cut => exact congrArg f (read cut)

variable (r : Fin 2)

/-- The source's pads leaves are the model's cut's, by tree position. -/
theorem srcZk_padLeaf :
    ((srcZk s t z c w cell 0).rep r.val).padLeaf =
      padLeafC z.table t (czZk s t z.table c) (cutZk s t z c w cell) r := by
  refine (srcZk_rep z c w cell r (·.padLeaf) fun _ _ _ _ _ _ => rfl).trans ?_
  simp only [repSrcC]

/-- The source's masked value at an index `k < n_E` is the view's. -/
theorem srcZk_masked {k : ℕ} (hk : k < (tabCZ s t z c).tab.nE) :
    ((srcZk s t z c w cell 0).rep r.val).masked k = FlockLevel3.GF128.val ((vZk s t z c w cell).masked r ⟨k, hk⟩) := by
  refine (srcZk_rep z c w cell r (·.masked k) fun _ _ _ _ _ _ => rfl).trans ((dite_eq_left hk).trans ?_)
  obtain ⟨_, _, _, _, h⟩ := cutZk_kept z c w cell
  rw [h]
  rfl

/-- The source's switched vector of region claim `k − 2` is the view's. -/
theorem srcZk_sv_region {k : ℕ} (hk2 : ¬ k < 2) (hkr : k - 2 < (tabCZ s t z c).tab.nR) :
    ((srcZk s t z c w cell 0).rep r.val).sv k =
      Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sReg ⟨k - 2, hkr⟩ v) := by
  refine (srcZk_rep z c w cell r (·.sv k) fun _ _ _ _ _ _ => rfl).trans
    ((ite_eq_right hk2).trans ((dite_eq_left hkr).trans ?_))
  obtain ⟨_, _, _, _, h⟩ := cutZk_kept z c w cell
  rw [h]
  rfl

/-- The source's `ȳ` is the view's. -/
theorem srcZk_ybar : ((srcZk s t z c w cell 0).rep r.val).ybar =
    Array.ofFn fun i => Claims.ZKMal.Masked.kVal ((vZk s t z c w cell).ybar r i) := by
  refine (srcZk_rep z c w cell r (·.ybar) fun _ _ _ _ _ _ => rfl).trans ?_
  obtain ⟨_, _, _, _, h⟩ := cutZk_kept z c w cell
  rw [h]
  rfl

/-- The source's triple openings and `τ` commitment are the view's. -/
theorem srcZk_inner :
    ((srcZk s t z c w cell 0).rep r.val).rhoIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).1 ∧
      ((srcZk s t z c w cell 0).rep r.val).sigmaIn = FlockLevel3.GF128.val ((vZk s t z c w cell).inner r).2 ∧
      ((srcZk s t z c w cell 0).rep r.val).tauCom = (vZk s t z c w cell).tauCom r := by
  obtain ⟨_, _, _, _, h⟩ := cutZk_kept z c w cell
  have read {α : Type} (f : FlockComplete.RepSrc → α) := srcZk_rep z c w cell r f
  rw [h] at read
  exact ⟨read (·.rhoIn) fun _ _ _ _ _ _ => rfl, read (·.sigmaIn) fun _ _ _ _ _ _ => rfl,
    read (·.tauCom) fun _ _ _ _ _ _ => rfl⟩

variable {r}

/-- The source's switched vector of masked claim `2r + k` is the view's `ŝ`, where repetition `r`'s opening check
passes. -/
theorem srcZk_sv_masked (hpass : PassesZ s t z c r .opening) {k : ℕ} (hk2 : k < 2)
    (h4 : 2 * r.val + k < (tabCZ s t z c).tab.nC) : ((srcZk s t z c w cell 0).rep r.val).sv k =
      Array.ofFn fun v => FlockLevel3.GF128.val ((vZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩ v) := by
  have hrep : (tabCZ s t z c).rep ⟨2 * r.val + k, h4⟩ = r := Composed.rep_of_lt r (2 * r.val + k) (by omega)
  have hs : (cutZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩ = some ((vZk s t z c w cell).sHat ⟨2 * r.val + k, h4⟩) :=
    cutZk_cases z c w cell (fun cut => cut.sHat ⟨2 * r.val + k, h4⟩ = _) rfl
      (ite_eq_left ((congrArg (PassesZ s t z c · .opening) hrep).mpr hpass))
  refine (srcZk_rep z c w cell r (·.sv k) fun _ _ _ _ _ _ => rfl).trans
    ((ite_eq_left hk2).trans ((dite_eq_left h4).trans ?_))
  rw [hs]

/-- Where repetition `r`'s restart passes, the source's `y₁'` is the view's, and its salts of levels ≥ 1 are read back
from the string the model hands Ligerito. -/
theorem srcZk_restarted (hpass : PassesZ s t z c r .restart) : ((srcZk s t z c w cell 0).rep r.val).y1 =
        (Array.ofFn fun i => Claims.ZKMal.Masked.kVal ((vZk s t z c w cell).y1 r i)) ∧
      ((srcZk s t z c w cell 0).rep r.val).hiSalt = Claims.ZKMal.Masked.blobSalt z.table.sch.levels
        (Claims.ZKMal.Masked.saltBlob z.table.sch.levels (Claims.ZKMal.Masked.hiSalt z.table.sch.levels
          ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r))) := by
  obtain ⟨hy, hl⟩ := cutZk_cases z c w cell (fun cut => cut.y1 r = some ((vZk s t z c w cell).y1 r) ∧
    cut.lig r = some ((vZk s t z c w cell).lig r)) ⟨rfl, rfl⟩ ⟨ite_eq_left hpass, ite_eq_left hpass⟩
  refine ⟨(srcZk_rep z c w cell r (·.y1) fun _ _ _ _ _ _ => rfl).trans ?_,
    (srcZk_rep z c w cell r (·.hiSalt) fun _ _ _ _ _ _ => rfl).trans ?_⟩
  · simp only [repSrcC, hy]
  · simp only [repSrcC, hl]
    rfl

/-- The source's `Y` is the view's, where repetition `r`'s inner check passes. -/
theorem srcZk_y (hpass : PassesZ s t z c r .inner) : ((srcZk s t z c w cell 0).rep r.val).y =
    Array.ofFn (Claims.ZKMal.Masked.yAt ((vZk s t z c w cell).Y1 r) ((vZk s t z c w cell).Y2 r)) := by
  obtain ⟨h1, h2⟩ := cutZk_cases z c w cell (fun cut => cut.Y1 r = some ((vZk s t z c w cell).Y1 r) ∧
    cut.Y2 = (vZk s t z c w cell).Y2) ⟨rfl, rfl⟩ ⟨ite_eq_left hpass, rfl⟩
  refine (srcZk_rep z c w cell r (·.y) fun _ _ _ _ _ _ => rfl).trans ?_
  simp only [repSrcC, h1, h2]

end Cut

end FlockArgument.Masked
