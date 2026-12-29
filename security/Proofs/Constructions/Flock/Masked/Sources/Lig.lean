import Proofs.Constructions.Flock.Masked.Sources.Piop

/-!
# Level 0's opening's values in the source

What level 0's opening reads of the source is six values (`LigOodZ`, `LigMsgZ`, `LigSumsZ`, `LigY1Z`, `LigYbarZ`,
`LigSaltZ`), and `srcLigZ_of_fields` is `SrcLigZ` from them. Four are proved here, the two that read the opening's basis
in `Sources/Lig/Lane.lean`.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open private fitBytes_fit192 from Proofs.Flock.Claims.ZK.SimLig

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- Repetition `r`'s round after its PIOP, Ligerito's first. -/
def p0Z (s : Setting) (t : _root_.Flock.Stmt) (r : ℕ) : ℕ := repAt s r + FlockComplete.piopRoundsZk s.spec t

/-- Repetition `r`'s switched vectors at Core's answers: the honest ring switch's. -/
noncomputable abbrev swsZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (extras : Array _root_.Flock.Claim) : Array _root_.Flock.Switched :=
  Claims.ZKMal.Masked.swsAt (stZ t) (liveAnswers s c.2) (repAt s r) (trZ t w cell) extras

/-- `P` holds at every repetition, satisfying witness, cell and coins with no refusal seen before round `n`, at the
table's extra claims at the link's points. -/
def LigEachZ (s : Setting) (t : _root_.Flock.Stmt)
    (P : Claims.Flock.Wit → (Message × Live s) → Claims.ZKMal.Masked.ExeCell → ℕ → Fin 2 →
      Array _root_.Flock.Claim → Prop) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras → P w c cell n r extras

/-- Repetition `r`'s basis at Core's coins: its switched vectors'. -/
noncomputable abbrev basisZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (extras : Array _root_.Flock.Claim) : Array _root_.Flock.F128 :=
  FlockComplete.basisVals (swsZ s t c w cell r.val extras) ((stZ t).m - 7)

/-- The one table's packed table, at the honest trace. -/
noncomputable abbrev tabLZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Array _root_.Flock.F128 :=
  FlockComplete.packed (trZ t w cell) (stZ t).m

/-- Repetition `r`'s source. -/
noncomputable abbrev srcLZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) : FlockComplete.RepSrc :=
  (srcZk s t z c w cell 0).rep r.val

/-- Repetition `r`'s source holds what the honest opening computes at Core's coins from round `p0Z` on, with the basis
of the PIOP's switched vectors. -/
def LigHypZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r extras =>
  FlockComplete.LigLock.LigHyp (liveCoin s c.2) n (p0Z s t r.val) (stZ t).merkle z.sch (tabLZ t w cell)
    (basisZ s t c w cell r extras) (layZ t z) (padsZ t z cell r.val).h r.val z.tPad ((maskTape cell).extra 0)
    ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val) (srcLZ s t z c w cell r)

/-- `SrcLigZ` from the source's values at Core's coins. -/
theorem srcLigZ_of {z : ZkHidden.ZkTab t} (h : LigHypZ s t z) : SrcLigZ s t z := by
  intro hc w hw c cell n hn r dom cm0 ic extras he l hl zp lp ss T sws t' l' hp
  have hr : ∀ k < n, FlockComplete.coinOf (liveAnswers s c.2 k) = liveCoin s c.2 k := fun _ _ => rfl
  have hp' := FlockComplete.LigLock.piopPZk_cut_ok _ n (liveAnswers s c.2) hr _ _ _ _ _ _ _ _ _ hp
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hm : 14 ≤ (stZ t).m := by rw [stZ_setup]; show 14 ≤ t.m; omega
  obtain ⟨hsize, hsws⟩ := FlockComplete.LigLock.piopPZk_exact _ _ hm _ _ _ _ _ _ _ _ hp'
  obtain ⟨p, sample, hfit, hT, hcnt, hs⟩ := hc
  have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
  have hex : extras.size = t.regions.size * s.spec.points := by
    rw [stZ_setup] at he
    rw [FlockComplete.JsonRT.extraClaims_size he]
    simp [ptsLZ]
  have hslot : l'.size = p0Z s t r.val := by
    rw [hsize, hl, p0Z, stZ_setup]
    unfold FlockComplete.piopZk FlockComplete.piopRoundsZk
    rw [hex]
    show _ + (3 + (t.m - 6) + (3 + (t.c.kLog - 6)) + (3 + t.regions.size * s.spec.points)) =
      _ + (t.m + t.c.kLog - 6 + (2 + s.spec.points * t.regions.size + 1))
    rw [Nat.mul_comm s.spec.points]
    omega
  rw [hl] at hsws
  rw [hslot, show sws = swsZ s t c w cell r.val extras from hsws]
  exact h ⟨p, sample, hfit, hT, hcnt, hs⟩ w hw c cell n hn r extras he

/-! ## The six values -/

section Fields

open FlockComplete FlockComplete.LigLock

/-- Level 0's masked out-of-domain value is the packed honest trace's multilinear extension at the point, plus its
pad. -/
def LigOodZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell _ r _ =>
  (srcLZ s t z c w cell r).masked ((layZ t z).lgOod 0) =
    mleF (tabLZ t w cell) (zS (liveCoin s c.2) (p0Z s t r.val) z.sch.n) + (padsZ t z cell r.val).h[(layZ t z).lgOod 0]!

/-- Level 0's masked lane messages are the honest ones plus their pads. -/
def LigMsgZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  LigEachZ s t fun w c cell _ r extras =>
  ∀ i < z.sch.k0, mmOf (srcLZ s t z c w cell r) (layZ t z) i =
    maskMsg (layZ t z) (padsZ t z cell r.val).h i
      (roundPoly (tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
        (wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i))

/-- Level 0's pair's masked sums are the honest ones plus their pads. -/
def LigSumsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  LigEachZ s t fun w c cell _ r extras =>
  let src := srcLZ s t z c w cell r
  let lay := layZ t z
  let h := (padsZ t z cell r.val).h
  let wk := wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n z.sch.k0
  let N := (tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size
  (⟨src.masked (lay.lgE 0 0), src.masked (lay.lgE 0 1)⟩ : _root_.Flock.F256) =
      dotK wk (embedF ((Array.range N).map ((maskTape cell).extra 0 (2 * r.val)))) + ⟨h[lay.lgE 0 0]!, h[lay.lgE 0 1]!⟩ ∧
    (⟨src.masked (lay.lgE 1 0), src.masked (lay.lgE 1 1)⟩ : _root_.Flock.F256) =
      dotK wk (embedF ((Array.range N).map ((maskTape cell).extra 0 (2 * r.val + 1)))) +
        ⟨h[lay.lgE 1 0]!, h[lay.lgE 1 1]!⟩

/-- Where the pair's coins are answered and independent, the restart's `y₁'` is the packed honest trace folded by the
lane challenges plus the pair's coins times the extra lanes. -/
def LigY1Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  let tk := tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0
  let ρ := rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0
  p0Z s t r.val + 3 + z.sch.k0 < n → _root_.Flock.Zk.rhoIndependent ρ = true →
    (srcLZ s t z c w cell r).y1 = (Array.range tk.size).map fun i =>
      tk[i]! + ρ.1.smul ((Array.range tk.size).map ((maskTape cell).extra 0 (2 * r.val)))[i]! +
        ρ.2.smul ((Array.range tk.size).map ((maskTape cell).extra 0 (2 * r.val + 1)))[i]!

/-- Where the pair's coins are answered and independent, the restart's `ȳ` is the lane paddings folded by the lane
challenges plus the pair's coins times the extra lanes' paddings. -/
def LigYbarZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  let ρ := rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0
  let lp := (maskTape cell).lanePad 0
  let L := 2 ^ (z.sch.levels.getD 0 default).lanes
  p0Z s t r.val + 3 + z.sch.k0 < n → _root_.Flock.Zk.rhoIndependent ρ = true →
    (srcLZ s t z c w cell r).ybar = (Array.range z.tPad).map fun i =>
      (List.range L).foldl
        (fun acc l => acc +
          ((_root_.Flock.eqTableK ((Array.range z.sch.k0).map (chS (liveCoin s c.2) (p0Z s t r.val))))[l]!).smul
            (lp l i))
        (ρ.1.smul (lp (L + 2 * r.val) i) + ρ.2.smul (lp (L + 2 * r.val + 1) i))

/-- Where the pair's coins are answered and independent, the source's salts of levels ≥ 1 are the tape's. -/
def LigSaltZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop := LigEachZ s t fun w c cell n r _ =>
  p0Z s t r.val + 3 + z.sch.k0 < n →
    _root_.Flock.Zk.rhoIndependent (rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0) = true →
    ∀ i, 1 ≤ i → i < z.sch.levels.size → ∀ q < 2 ^ (z.sch.levels.getD i default).d,
      fitBytes (stZ t).merkle.saltBytes ((srcLZ s t z c w cell r).hiSalt i q) =
        fitBytes (stZ t).merkle.saltBytes ((maskTape cell).salt 0 r.val i q)

end Fields

/-- The source holds the opening's values, given the six. -/
theorem ligHypZ_of {z : ZkHidden.ZkTab t} (hood : LigOodZ s t z) (hmsg : LigMsgZ s t z) (hsum : LigSumsZ s t z)
    (hy1 : LigY1Z s t z) (hybar : LigYbarZ s t z) (hsalt : LigSaltZ s t z) : LigHypZ s t z := by
  intro hc w hw c cell n hn r extras he
  obtain ⟨h25, -, hsm, hk0, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, h2, -⟩ := hdim
  exact
    { k0 := hk0
      n0 := by omega
      levels := h2
      ood := hood hc w hw c cell n hn r extras he
      msg := hmsg hc w hw c cell n hn r extras he
      e0 := (hsum hc w hw c cell n hn r extras he).1
      e1 := (hsum hc w hw c cell n hn r extras he).2
      y1 := hy1 hc w hw c cell n hn r extras he
      ybar := hybar hc w hw c cell n hn r extras he
      salt := hsalt hc w hw c cell n hn r extras he }

/-- `SrcLigZ` from the six values. -/
theorem srcLigZ_of_fields {z : ZkHidden.ZkTab t} (hood : LigOodZ s t z) (hmsg : LigMsgZ s t z)
    (hsum : LigSumsZ s t z) (hy1 : LigY1Z s t z) (hybar : LigYbarZ s t z) (hsalt : LigSaltZ s t z) :
    SrcLigZ s t z :=
  srcLigZ_of (ligHypZ_of hood hmsg hsum hy1 hybar hsalt)

/-- Element `e` of repetition `q`'s round `f` after its PIOP is Core's coin at round `p0Z s t q + f sch`. -/
theorem ligCoin_p0Z (z : ZkHidden.ZkTab t) (ω : Live s) (q : ℕ) (f : _root_.Flock.Schedule → ℕ) (e : ℕ) :
    ligCoin s t ω q f e = liveCoin s ω (p0Z s t q + f z.sch) e := by
  unfold ligCoin repCoin ligOff p0Z
  rw [z.hz]
  simp only [Nat.add_assoc]

/-- The `eq` weights of level 0's out-of-domain point are the executable's `eq` table at the reply to round `p0Z`. -/
theorem eqAt_oodPointZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {y : ℕ}
    (hy : y < 2 ^ (z.table.S.m - 7)) :
    FlockSoundness.Model.eqAt (Composed.oodPoint z.table t (czZk s t z.table c) r 0) y =
      FlockLevel3.GF128.of (_root_.Flock.eqTable (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val)
        z.sch.n))[y]! :=
  Claims.ZKMal.Masked.eqAt_oodPointAt z (czZk s t z.table c) r _ _ (fun i _ _ => by
    show ligCoin s t c.2 r.val (fun _ => 0) i = _
    rw [ligCoin_p0Z z]
    rfl) hy

/-- Level 0's out-of-domain value holds in the source. -/
theorem ligOodZ (z : ZkHidden.ZkTab t) : LigOodZ s t z := by
  intro hc w hw c cell n hn r extras he
  obtain ⟨h25, h35, hsm, hk0, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, -⟩ := hdim
  have hm : z.table.S.m = t.m := rfl
  have hlo : Composed.layOf z.table t = layZ t z := (layZ_eq t z).symm
  have hk : (layZ t z).lgOod 0 < (layZ t z).hab := by
    rw [← hlo]
    simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.lgOod,
      _root_.Flock.Zk.PadLayout.hab]
    omega
  rw [srcZk_masked_pad z c w cell r hk]
  congr 1
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  rw [← hlo]
  unfold tabLZ
  rw [hmL]
  exact Claims.ZKMal.Masked.lgOodAt z (czZk s t z.table c) r _ _ _ (zwZ s t z c w cell) _ (FlockComplete.JsonRT.packed_size _ _)
    (fun y hy => FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy (show 7 ≤ t.m by omega))
    fun y hy => eqAt_oodPointZ z c r hy

/-- The reading's lane paddings, extra lanes and their paddings are the cell's. -/
theorem lanes_cellZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    (∀ (l : Fin (tabZk z.table t).z.nL) (k : Fin (tabZk z.table t).z.tpad),
      (cellRandZk z c cell).1.2.1.1 l k = fOf ((maskTape cell).lanePad 0 l.val k.val)) ∧
    (∀ (r i : Fin 2) (col : Fin (tabZk z.table t).z.L),
      (cellRandZk z c cell).1.2.1.2.1 r i col = fOf ((maskTape cell).extra 0 (2 * r.val + i.val) col.val)) ∧
    (∀ (r i : Fin 2) (k : Fin (tabZk z.table t).z.tpad),
      (cellRandZk z c cell).1.2.1.2.2 r i k =
        fOf ((maskTape cell).lanePad 0 (2 ^ (lv0Z z).lanes + (2 * r.val + i.val)) k.val)) := by
  rw [cellRandZk_eq]
  exact lanePads_readZ z cell

/-- The model's lane challenge `q` is `chS`'s at Core's coins from `p0Z`. -/
theorem lane_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) (q : ℕ) (hq : q < z.table.sch.k0) :
    (czZk s t z.table c).rest.lane r ⟨q, hq⟩ = FlockComplete.LigLock.chS (liveCoin s c.2) (p0Z s t r.val) q := by
  show coreK s c.2 (repAt s r.val + ligOff s t fun _ => 2 + q) = _
  have e : repAt s r.val + ligOff s t (fun _ => 2 + q) = p0Z s t r.val + 2 + q := by
    unfold ligOff p0Z
    rw [z.hz]
    dsimp only
    omega
  rw [e]
  rfl

/-- The model's pair `ρ` is `rhoS`'s at Core's coins from `p0Z`. -/
theorem rho_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    (czZk s t z.table c).rho r = FlockComplete.LigLock.rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0 := by
  have e : repAt s r.val + (rhoOff s t).getD 0 = p0Z s t r.val + 2 + z.sch.k0 := by
    rw [rhoOff_eq (s := s) z.hz]
    unfold ligOff p0Z
    rw [z.hz]
    dsimp only [Option.getD_some]
    omega
  show (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1)) = _
  rw [e, show p0Z s t r.val + 2 + z.sch.k0 + 1 = p0Z s t r.val + 3 + z.sch.k0 by omega]
  rfl

/-- The source's `ȳ` is the view's, at refused coins too. -/
theorem srcZk_ybar (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ((srcZk s t z c w cell 0).rep r.val).ybar = Array.ofFn fun i =>
      Claims.ZKMal.Masked.kVal ((tabCZ s t z c).tab.ybar (cellRandZk z c cell).1.2.1.1
        (cellRandZk z c cell).1.2.1.2.2 r i) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    rfl

/-- The restart's `ȳ` holds in the source. -/
theorem ligYbarZ (z : ZkHidden.ZkTab t) : LigYbarZ s t z := by
  intro hc w hw c cell n hn r extras he
  dsimp only
  intro _ _
  unfold srcLZ
  rw [srcZk_ybar]
  exact Claims.ZKMal.Masked.ybarAt z (czZk s t z.table c) r _ _ (lane_czZk z c r) (rho_czZk z c r) ((maskTape cell).lanePad 0)
    (lanes_cellZ z c cell).1 ((lanes_cellZ z c cell).2.2 r)

/-- Repetition `r`'s pair's round is `p0Z`'s plus `2 + k₀`. -/
theorem rhoOffZ (z : ZkHidden.ZkTab t) (r : ℕ) : repAt s r + (rhoOff s t).getD 0 = p0Z s t r + 2 + z.sch.k0 := by
  rw [rhoOff_eq (s := s) z.hz]
  unfold ligOff p0Z
  rw [z.hz]
  dsimp only [Option.getD_some]
  omega

/-- Where Core's coins answer the pair before round `n`, with no refusal seen, repetition `r`'s restart passes in the
model. -/
theorem restartZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) {n : ℕ}
    (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) (h : p0Z s t r.val + 3 + z.sch.k0 < n) :
    FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0 r
      .restart :=
  passesZ_of hc z c hn r .restart (by
    show repAt s r.val + (rhoOff s t).getD 0 + 2 ≤ n
    rw [rhoOffZ z r.val]
    omega)

/-- The source's `y₁'` is the view's where repetition `r`'s restart passes. -/
theorem srcZk_y1 (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (hpass : FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0
      r .restart) :
    ((srcZk s t z c w cell 0).rep r.val).y1 = Array.ofFn fun i =>
      Claims.ZKMal.Masked.kVal ((tabCZ s t z c).tab.y1' (witZk z.table t w) (cellRandZk z c cell).1.1
        (cellRandZk z c cell).1.2.1.2.1 r i) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    have hs : (((tabZk z.table t).T (czZk s t z.table c)).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c))
        (vZk s t z c w cell)).y1 r = some ((vZk s t z c w cell).y1 r) := ite_eq_left hpass
    rw [hs]
    rfl

/-- The restart's `y₁'` holds in the source. -/
theorem ligY1Z (z : ZkHidden.ZkTab t) : LigY1Z s t z := by
  intro hc w hw c cell n hn r extras he
  dsimp only
  intro hlt _
  have hS := restartZ_of hc z c hn r hlt
  obtain ⟨-, -, -, -, -, hk7⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  unfold srcLZ
  rw [srcZk_y1 z c w cell r hS]
  exact Claims.ZKMal.Masked.y1At z (czZk s t z.table c) r _ _ (lane_czZk z c r) (rho_czZk z c r) (tabLZ t w cell) _ _
    ((maskTape cell).extra 0) (by unfold tabLZ; rw [FlockComplete.JsonRT.packed_size, hmL])
    (fun y hy => by
      unfold tabLZ
      rw [hmL]
      exact FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy (show 7 ≤ t.m by omega))
    ((lanes_cellZ z c cell).2.1 r)

/-- The source's salts of levels ≥ 1, where repetition `r`'s restart passes, read back from the string the model hands
Ligerito. -/
theorem srcZk_hiSalt (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2)
    (hpass : FlockSoundness.ZK.Session.passes (fun _ : Fin 1 => (tabCZ s t z c).tab) (fun _ => (tabCZ s t z c).rep) 0
      r .restart) :
    ((srcZk s t z c w cell 0).rep r.val).hiSalt = Claims.ZKMal.Masked.blobSalt z.table.sch.levels
      (Claims.ZKMal.Masked.saltBlob z.table.sch.levels
        (Claims.ZKMal.Masked.hiSalt z.table.sch.levels
          ((cellRandZk z c cell).1.2.2.2.2.2.2.2.2.2.2.2.2.2.2 r))) := by
  unfold srcZk oZk outExe
  split
  · simp only [srcOf, tabSrcViewC, ↓reduceIte, r.isLt, ↓reduceDIte, tabSrcCutC, repSrcC]
    rfl
  · simp only [srcOf, tabSrcCutC, ↓reduceIte, r.isLt, ↓reduceDIte, repSrcC]
    have hs : (((tabZk z.table t).T (czZk s t z.table c)).tab.abort (sentAt (tabZk z.table t) (czZk s t z.table c))
        (vZk s t z c w cell)).lig r = some ((vZk s t z c w cell).lig r) := ite_eq_left hpass
    rw [hs]
    rfl

/-- The salts of levels ≥ 1 hold in the source. -/
theorem ligSaltZ (z : ZkHidden.ZkTab t) : LigSaltZ s t z := by
  intro hc w hw c cell n hn r extras he hlt _ i hi1 hi2 q hq
  have hS := restartZ_of hc z c hn r hlt
  have hat := Claims.ZKMal.Masked.hiAt_sch z hi1 hi2 hq
  have hms : (stZ t).merkle.saltBytes = 192 := by
    obtain ⟨p, sample, -, hT, hcnt, hs⟩ := hc
    obtain ⟨hst, -, -⟩ := masked_setupHidden hT hcnt hs
    have hm : (stZ t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := by
      rw [stZ_setup]
      exact FlockSoundness.Discharge.HiddenExec.setupHidden_hm96
        ((FlockSoundness.Discharge.ZkExec.zkTags_merkleLeaf _).trans hT.leaf) hst
    rw [hm]
    rfl
  unfold srcLZ
  rw [srcZk_hiSalt z c w cell r hS, Claims.ZKMal.Masked.LigPf.blobSalt_saltBlob hat, saltHi_readZ z c cell r hat, hms]
  exact fitBytes_fit192 _

end FlockArgument.Masked
