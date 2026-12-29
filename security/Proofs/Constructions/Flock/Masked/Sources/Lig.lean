import Proofs.Constructions.Flock.Masked.Sources.Piop

/-!
# Level 0's opening's values in the source

`srcLigZ`: the source holds what the honest level-0 opening computes, each field of the deployed `LigHyp`: the model's
lane tables, lane bases and coins are the opening's at Core's coins, and its masked values the clear ones plus the pads.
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

/-- Repetition `r`'s basis at Core's coins: its switched vectors'. -/
noncomputable abbrev basisZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) (extras : Array _root_.Flock.Claim) : Array _root_.Flock.F128 :=
  FlockComplete.basisVals (swsZ s t c w cell r.val extras) ((stZ t).m - 7)

/-- The one table's packed table, at the honest trace. -/
noncomputable abbrev tabLZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Array _root_.Flock.F128 :=
  FlockComplete.packed (trZ t w cell) (stZ t).m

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

/-- Repetition `r`'s pair's round is `p0Z`'s plus `2 + k₀`. -/
theorem rhoOffZ (z : ZkHidden.ZkTab t) (r : ℕ) : repAt s r + (rhoOff s t).getD 0 = p0Z s t r + 2 + z.sch.k0 := by
  rw [rhoOff_eq (s := s) z.hz]
  unfold ligOff p0Z
  rw [z.hz]
  dsimp only [Option.getD_some]
  omega

/-- The model's pair `ρ` is `rhoS`'s at Core's coins from `p0Z`. -/
theorem rho_czZk (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    (czZk s t z.table c).rho r = FlockComplete.LigLock.rhoS (liveCoin s c.2) (p0Z s t r.val) z.sch.k0 := by
  show (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1)) = _
  rw [rhoOffZ, show p0Z s t r.val + 2 + z.sch.k0 + 1 = p0Z s t r.val + 3 + z.sch.k0 by omega]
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

/-- The model's batched basis at Core's coins is the basis of the PIOP's switched vectors. -/
theorem openB_basisZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (y : ℕ) (hy : y < 2 ^ (t.m - 7)) :
    Composed.openB z.table t (czZk s t z.table c) r y =
      FlockSoundness.Refine.fOf (basisZ s t c w cell r extras)[y]! := by
  rw [stZ_setup] at he
  obtain ⟨hesz, hpt⟩ := extras_ptZ hc z c he
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  have hp2 : s.spec.points = 2 := by rw [hc.spec_eq]; rfl
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hslot : repAt s r.val + 3 + (t.m - 6) + 3 + (t.c.kLog - 6) + (2 + extras.size) =
      repAt s r.val + (ligOff s t (fun _ => 0) - 1) := by
    unfold ligOff
    rw [z.hz]
    dsimp only
    rw [hesz]
    unfold FlockComplete.piopRoundsZk
    rw [hp2]
    omega
  exact Claims.ZKMal.Masked.openB_basisAt z (czZk s t z.table c) r (stZ t) (stZ_setup t) (liveAnswers s c.2)
    (repAt s r.val) (trZ t w cell) extras (rF_czZk z c r) (rhoF_outZ z c r _) (tsF_lcZ z c r)
    (fun k => by
      show liveCoin s c.2 (repAt s r.val + (ligOff s t (fun _ => 0) - 1)) k.val = _
      rw [← hslot]
      rfl)
    (fun k i => by
      show liveCoin s c.2 (repAt s r.val + (6 + (t.m - 6) + (t.c.kLog - 6) + k.val)) i.val =
        liveCoin s c.2 (repAt s r.val + 3 + (t.m - 6) + 3 + (t.c.kLog - 6) + k.val) i.val
      exact congrArg (fun q => liveCoin s c.2 q i.val) (by omega))
    hesz hpt y hy

/-- The table the view masks is the packed honest trace, word by word. -/
theorem tabLZ_words (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : (tabLZ t w cell).size = 2 ^ (t.m - 7) ∧
      ∀ y < 2 ^ (t.m - 7), Composed.wordOf (zwZ s t z c w cell) y = FlockSoundness.Refine.fOf (tabLZ t w cell)[y]! := by
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  unfold tabLZ
  rw [stZ_m]
  exact ⟨FlockComplete.JsonRT.packed_size _ _, fun y hy =>
    FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy (show 7 ≤ t.m by omega)⟩

/-- The model's lane tables `f` are `tabS`'s, from the packed honest trace. -/
theorem laneF_tabSZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ∀ i ≤ z.sch.k0,
      (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i).size = 2 ^ (t.m - 7 - i) ∧
      ∀ y < 2 ^ (t.m - 7 - i),
        Composed.laneF z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i y =
          FlockComplete.Replay.Lg.gv (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
            y :=
  Claims.ZKMal.Masked.laneF_tabSAt z _ r _ _ _ _ (lane_czZk z c r) (tabLZ_words z c w cell).1 (tabLZ_words z c w cell).2

/-- The model's lane bases `B` are `wS`'s, from the basis plus the out-of-domain term. -/
theorem laneB_wSZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) :
    ∀ i ≤ z.sch.k0,
      (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i).size =
        2 ^ (t.m - 7 - i) ∧
      ∀ y < 2 ^ (t.m - 7 - i), Composed.laneB z.table t (czZk s t z.table c) r i y =
        FlockComplete.Replay.Lg.gv
          (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i) y := by
  have hbsz : (basisZ s t c w cell r extras).size = 2 ^ (t.m - 7) := by
    unfold basisZ
    simp only [FlockComplete.basisVals, Array.size_map, Array.size_range]
    rw [stZ_m]
  exact Claims.ZKMal.Masked.laneB_wSAt z _ r _ _ _ (lane_czZk z c r) hbsz (openB_basisZ hc z c w cell r he)
    (fun y hy => eqAt_oodPointZ z c r hy) fun _ => by
      show ligCoin s t c.2 r.val (fun _ => 1) 0 = _
      rw [ligCoin_p0Z z]

/-- Before a round with no refusal seen, the source holds what the honest level-0 opening computes at Core's coins from
round `p0Z` on, with the basis of the PIOP's switched vectors. -/
theorem ligHypZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2)
    {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) :
    FlockComplete.LigLock.LigHyp (liveCoin s c.2) n (p0Z s t r.val) (stZ t).merkle z.sch (tabLZ t w cell)
      (basisZ s t c w cell r extras) (layZ t z) (padsZ t z cell r.val).h r.val z.tPad ((maskTape cell).extra 0)
      ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val) ((srcZk s t z c w cell 0).rep r.val) := by
  obtain ⟨h25, h35, hsm, hk0, -, ⟨hn7, h2, -⟩, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hT := tabLZ_words z c w cell
  have hlay := layZ_eq t z
  obtain ⟨hpad, hextra, hpad'⟩ := lanes_cellZ z c cell
  have hF := laneF_tabSZ z c w cell r
  have hB := laneB_wSZ hc z c w cell r he
  have hm : z.table.S.m = t.m := rfl
  have hkk : z.table.sch.k0 = z.sch.k0 := rfl
  have hab : (layZ t z).lgOod 0 < (layZ t z).hab ∧ (∀ i < z.sch.k0, ∀ q < 4, (layZ t z).lgMsg i q < (layZ t z).hab) ∧
      ∀ i < 2, ∀ q < 2, (layZ t z).lgE i q < (layZ t z).hab := by
    rw [hlay]
    simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.lgOod,
      _root_.Flock.Zk.PadLayout.lgMsg, _root_.Flock.Zk.PadLayout.lgE, _root_.Flock.Zk.PadLayout.hab]
    exact ⟨by omega, fun i hi q hq => by omega, fun i hi q hq => by omega⟩
  have hsum := fun i : Fin 2 => Claims.ZKMal.Masked.lgSumsAt (P := Claims.ZKMal.Masked.PE) z (czZk s t z.table c) r _ _ _
    (zwZ s t z c w cell) ((cellRandZk z c cell).1.2.1.2.1 r) (hB _ le_rfl) (hF _ le_rfl).1 i
    ((maskTape cell).extra 0 (2 * r.val + i.val)) (hextra r i)
  rw [← hlay] at hsum
  have hpair (i : Fin 2) : (⟨((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).lgE i.val 0),
      ((srcZk s t z c w cell 0).rep r.val).masked ((layZ t z).lgE i.val 1)⟩ : _root_.Flock.F256) =
      FlockComplete.dotK (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras)
        z.sch.n z.sch.k0) (FlockComplete.embedF ((Array.range (FlockComplete.LigLock.tabS (liveCoin s c.2)
          (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size).map ((maskTape cell).extra 0 (2 * r.val + i.val)))) +
        ⟨(padsZ t z cell r.val).h[(layZ t z).lgE i.val 0]!, (padsZ t z cell r.val).h[(layZ t z).lgE i.val 1]!⟩ := by
    rw [srcZk_masked_pad z c w cell r (hab.2.2 i.val i.isLt 0 (by omega)),
      srcZk_masked_pad z c w cell r (hab.2.2 i.val i.isLt 1 (by omega))]
    exact congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) (hsum i)
  exact
    { k0 := hk0
      n0 := by omega
      levels := h2
      ood := by
        rw [srcZk_masked_pad z c w cell r hab.1, hlay]
        congr 1
        exact Claims.ZKMal.Masked.lgOodAt z (czZk s t z.table c) r _ _ _ (zwZ s t z c w cell) _ hT.1 hT.2 fun y hy => eqAt_oodPointZ z c r hy
      msg := fun i hi => by
        have key := Claims.ZKMal.Masked.lgMsgAt z (czZk s t z.table c) r _ _ _ _ (zwZ s t z c w cell)
          ((cellRandZk z c cell).1.2.1.2.1 r) hF hB i hi
        unfold FlockComplete.LigLock.mmOf FlockComplete.maskMsg
        rw [srcZk_masked_pad z c w cell r (hab.2.1 i hi 0 (by omega)),
          srcZk_masked_pad z c w cell r (hab.2.1 i hi 1 (by omega)),
          srcZk_masked_pad z c w cell r (hab.2.1 i hi 2 (by omega)),
          srcZk_masked_pad z c w cell r (hab.2.1 i hi 3 (by omega)), ← key, ← hlay]
        rfl
      e0 := hpair 0
      e1 := hpair 1
      y1 := fun hlt _ => by
        rw [srcZk_y1 z c w cell r (restartZ_of hc z c hn r hlt)]
        exact Claims.ZKMal.Masked.y1At z (czZk s t z.table c) r _ _ (lane_czZk z c r) (rho_czZk z c r) (tabLZ t w cell)
          _ _ ((maskTape cell).extra 0) hT.1 hT.2 (hextra r)
      ybar := fun _ _ => by
        rw [srcZk_ybar]
        exact Claims.ZKMal.Masked.ybarAt z (czZk s t z.table c) r _ _ (lane_czZk z c r) (rho_czZk z c r)
          ((maskTape cell).lanePad 0) hpad (hpad' r)
      salt := fun hlt _ i hi1 hi2 q hq => by
        have hat := Claims.ZKMal.Masked.hiAt_sch z hi1 hi2 hq
        rw [srcZk_hiSalt z c w cell r (restartZ_of hc z c hn r hlt), Claims.ZKMal.Masked.LigPf.blobSalt_saltBlob hat,
          saltHi_readZ z c cell r hat, stZ_setup, show (_root_.Flock.Setup.ofCircuit t).merkle = _ from merkleZ hc]
        exact fitBytes_fit192 _ }

/-- Before a round with no refusal seen, wherever repetition `r`'s honest PIOP returns, the source holds what the honest
level-0 opening computes at Core's coins. -/
theorem srcLigZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) {n : ℕ} (hn : ¬ RefBeforeZ s t c.2 n) (r : Fin 2) {dom : ByteArray}
    {cap root : ByteArray} {extras : Array _root_.Flock.Claim} (he : (stZ t).extra (ptsLZ s c.2) = .ok extras)
    {prior : Array (List _root_.Flock.F128)} {words : List ℕ} {l : Array Hash.Msg} (hl : l.size = repAt s r.val)
    {zp lp ss T sws t' l'}
    (hp : ((FlockComplete.piopPZk (FlockComplete.asksCut (liveCoin s c.2) n) (stZ t) (layZ t z)
        (padsZ t z cell r.val).h (trZ t w cell) cap root extras prior words).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (.ok ((zp, lp, ss, T, sws), t'), l')) :
    FlockComplete.LigLock.LigHyp (liveCoin s c.2) n l'.size (stZ t).merkle z.sch (tabLZ t w cell)
      (FlockComplete.basisVals sws ((stZ t).m - 7)) (layZ t z) (padsZ t z cell r.val).h r.val z.tPad
      ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
      ((srcZk s t z c w cell 0).rep r.val) := by
  have hp' := FlockComplete.LigLock.piopPZk_cut_ok _ n (liveAnswers s c.2) (fun _ _ => rfl) _ _ _ _ _ _ _ _ _ hp
  have hm : 14 ≤ (stZ t).m := (srcPiopZ hc z c w cell hn r he).1
  obtain ⟨hsize, hsws⟩ := FlockComplete.LigLock.piopPZk_exact _ _ hm _ _ _ _ _ _ _ _ hp'
  rw [hl] at hsws
  rw [show l'.size = p0Z s t r.val by rw [hsize, hl, piopZk_roundsZ z he]; rfl,
    show sws = swsZ s t c w cell r.val extras from hsws]
  exact ligHypZ hc z c w cell hn r he

end FlockArgument.Masked
