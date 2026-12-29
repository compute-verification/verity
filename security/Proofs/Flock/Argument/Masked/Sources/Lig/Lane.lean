import Proofs.Flock.Argument.Masked.Sources.Lig

/-!
# Level 0's lane rounds in the source

`srcLigZ`: the source holds level 0's opening's values. The two proved here read the opening's basis: the lane messages
(`ligMsgZ`) and the pair's sums (`ligSumsZ`).
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open private mk_val_eq
  from Proofs.Flock.Claims.ZK.SimLig

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The model's batched basis at Core's coins is the basis of the PIOP's switched vectors. -/
theorem openB_basisZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (y : ℕ) (hy : y < 2 ^ (t.m - 7)) :
    Composed.openB z.table t (czZk s t z.table c) r y =
      FlockSoundness.Refine.fOf (basisZ s t c w cell r extras)[y]! := by
  rw [stZ_setup] at he
  obtain ⟨hesz, hpt⟩ := extras_ptZ hc z c he
  obtain ⟨h25, -⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range z.hz
  obtain ⟨p, sample, -, hT, hcnt, hs⟩ := hc
  have hspec : s.spec = t.spec := (masked_setupHidden hT hcnt hs).2.1
  have hp2 : s.spec.points = 2 := by rw [hspec]; rfl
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

/-- The model's lane tables `f` are `tabS`'s, from the packed honest trace. -/
theorem laneF_tabSZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    ∀ i ≤ z.sch.k0,
      (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i).size = 2 ^ (t.m - 7 - i) ∧
      ∀ y < 2 ^ (t.m - 7 - i),
        Composed.laneF z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i y =
          FlockComplete.Replay.Lg.gv (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
            y := by
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  obtain ⟨-, -, -, -, -, hk7⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  have hM7 : 7 ≤ z.table.S.m := by
    have e : z.table.S.m = t.m := rfl
    omega
  refine Claims.ZKMal.Masked.laneF_tabSAt z _ r _ _ _ _ (lane_czZk z c r)
    (by unfold tabLZ; rw [FlockComplete.JsonRT.packed_size, hmL]) fun y hy => ?_
  unfold tabLZ
  rw [hmL]
  exact FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy hM7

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
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  have hbsz : (basisZ s t c w cell r extras).size = 2 ^ (t.m - 7) := by
    unfold basisZ
    simp only [FlockComplete.basisVals, Array.size_map, Array.size_range]
    rw [hmL]
  exact Claims.ZKMal.Masked.laneB_wSAt z _ r _ _ _ (lane_czZk z c r) hbsz (openB_basisZ hc z c w cell r he)
    (fun y hy => eqAt_oodPointZ z c r hy) fun _ => by
      show ligCoin s t c.2 r.val (fun _ => 1) 0 = _
      rw [ligCoin_p0Z z]

/-- The model's message in lane round `i` is the round polynomial of `tabS` and `wS` after the first `i` lane
challenges. -/
theorem laneMsg_roundPolyZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s c.2) = .ok extras) (i : ℕ) (hi : i < z.sch.k0) :
    (Composed.laneMsg z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i).1 =
        FlockSoundness.Refine.gOf (FlockComplete.roundPoly
          (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
          (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i)).1 ∧
      (Composed.laneMsg z.table t (czZk s t z.table c) r (zwZ s t z c w cell) i).2 =
        FlockSoundness.Refine.gOf (FlockComplete.roundPoly
          (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
          (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i)).2 :=
  Claims.ZKMal.Masked.laneMsg_roundPolyAt z _ r _ _ _ _ _ (laneF_tabSZ z c w cell r)
    (laneB_wSZ hc z c w cell r he) i hi

/-- Level 0's lane messages hold in the source. -/
theorem ligMsgZ (z : ZkHidden.ZkTab t) : LigMsgZ s t z := by
  intro hc w hw c cell n hn r extras he i hi
  have hk0 : z.table.sch.k0 = z.sch.k0 := rfl
  have hk : ∀ q < 4, (layZ t z).lgMsg i q < (layZ t z).hab := by
    intro q hq
    rw [layZ_eq]
    simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.lgMsg,
      _root_.Flock.Zk.PadLayout.hab]
    omega
  have e1 := Composed.honestAt_lgMsg_fst z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) i hi
  have e2 := Composed.honestAt_lgMsg_snd z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
    ((cellRandZk z c cell).1.2.1.2.1 r) i hi
  rw [← layZ_eq] at e1 e2
  obtain ⟨q1, q2⟩ := laneMsg_roundPolyZ hc z c w cell r he i hi
  unfold srcLZ
  unfold FlockComplete.LigLock.mmOf FlockComplete.maskMsg
  rw [srcZk_masked_pad z c w cell r (hk 0 (by omega)), srcZk_masked_pad z c w cell r (hk 1 (by omega)),
    srcZk_masked_pad z c w cell r (hk 2 (by omega)), srcZk_masked_pad z c w cell r (hk 3 (by omega))]
  exact Prod.ext (congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) (mk_val_eq (e1.trans q1)))
    (congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) (mk_val_eq (e2.trans q2)))

/-- Level 0's pair's sums hold in the source. -/
theorem ligSumsZ (z : ZkHidden.ZkTab t) : LigSumsZ s t z := by
  intro hc w hw c cell n hn r extras he
  dsimp only
  obtain ⟨htsz, -⟩ := laneF_tabSZ z c w cell r _ le_rfl
  obtain ⟨hwsz, hB⟩ := laneB_wSZ hc z c w cell r he _ le_rfl
  obtain ⟨-, hL', -, -, -, -⟩ := tabZ_z z
  obtain ⟨-, -, hl0, -, -, hk7⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  have hk7' : z.sch.k0 + (lv0Z z).cols + 7 = t.m := hk7
  have hLe : (tabZk z.table t).z.L = 2 ^ (t.m - 7 - z.sch.k0) := by
    rw [hL']
    congr 1
    omega
  have hk0 : z.table.sch.k0 = z.sch.k0 := rfl
  have hk : ∀ i < 2, ∀ q < 2, (layZ t z).lgE i q < (layZ t z).hab := by
    intro i hi q hq
    rw [layZ_eq]
    simp only [Composed.layOf, _root_.Flock.Zk.PadLayout.new, _root_.Flock.Zk.PadLayout.lgE,
      _root_.Flock.Zk.PadLayout.hab]
    omega
  have key : ∀ (i : Fin 2) (e : ℕ), e = 2 * r.val + i.val →
      (⟨FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
          ((cellRandZk z c cell).1.2.1.2.1 r) ((layZ t z).lgE i.val 0)),
        FlockLevel3.GF128.val (Composed.honestAt z.table t (czZk s t z.table c) r (zwZ s t z c w cell)
          ((cellRandZk z c cell).1.2.1.2.1 r) ((layZ t z).lgE i.val 1))⟩ : _root_.Flock.F256) =
        FlockComplete.dotK
          (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n z.sch.k0)
          (FlockComplete.embedF ((Array.range
            (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) z.sch.k0).size).map
              ((maskTape cell).extra 0 e))) := by
    intro i e he'
    subst he'
    apply mk_val_eq
    rw [layZ_eq]
    refine (Composed.honestAt_lgE z.table t (czZk s t z.table c) r (zwZ s t z c w cell) _ i).trans ?_
    rw [FlockComplete.Replay.gOf_dotK, hwsz]
    refine Claims.ZKMal.Masked.sum_fin_range hLe _ _ fun col hcol => ?_
    have hcol' : col < 2 ^ (t.m - 7 - z.sch.k0) := hLe ▸ hcol
    refine (mul_comm _ _).trans (congrArg₂ (· * ·) (hB col hcol') ?_)
    rw [FlockComplete.Replay.Lg.gv_embedF _ (by simp only [Array.size_map, Array.size_range]; rw [htsz]; exact hcol')]
    refine congrArg FlockLevel3.embed (((lanes_cellZ z c cell).2.1 r i ⟨col, hcol⟩).trans ?_)
    rw [getElem!_pos _ col (by simp only [Array.size_map, Array.size_range]; rw [htsz]; exact hcol'),
      Array.getElem_map, Array.getElem_range]
  have k0' := key 0 (2 * r.val) rfl
  have k1' := key 1 (2 * r.val + 1) rfl
  unfold srcLZ
  rw [srcZk_masked_pad z c w cell r (hk 0 (by omega) 0 (by omega)),
    srcZk_masked_pad z c w cell r (hk 0 (by omega) 1 (by omega)),
    srcZk_masked_pad z c w cell r (hk 1 (by omega) 0 (by omega)),
    srcZk_masked_pad z c w cell r (hk 1 (by omega) 1 (by omega))]
  exact ⟨congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) k0', congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) k1'⟩

/-- The source holds what the honest level-0 opening computes. -/
theorem srcLigZ (z : ZkHidden.ZkTab t) : SrcLigZ s t z :=
  srcLigZ_of_fields (ligOodZ z) (ligMsgZ z) (ligSumsZ z) (ligY1Z z) (ligYbarZ z) (ligSaltZ z)

end FlockArgument.Masked
