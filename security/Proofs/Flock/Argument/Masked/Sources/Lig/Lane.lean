import Proofs.Flock.Argument.Masked.Sources.Lig

/-!
# `SrcLigZ`: level 0's lane rounds at our table

The two of `SrcLigZ`'s six values that read the opening's basis, `LigMsgZ` and `LigSumsZ`, as the deployed `ligMsgE`,
`ligSumsE` are proved: the model's batched basis is the basis of the PIOP's switched vectors (`openB_basisZ`), so its
lane tables are `tabS` and `wS` on their entries (`laneF_tabSZ`, `laneB_wSZ`) and each lane message is their round
polynomial (`laneMsg_roundPolyZ`). `srcLigZ_of_hi`: `SrcLigZ` from the six, open only at `ReadHiZ`.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The opening's basis -/

/-- **The opening's basis at Core's coins** is the basis of the PIOP's switched vectors (`basisZ`): term by term, the
ring switch's `γ` and `rpp` coins are Core's at the repetition's rounds, and the claims' points past their first
coordinate are the model's (`abTail`, `cTail`, `extras_ptZ`) (the deployed `openB_basis`). -/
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
  set tr := trZ t w cell with htr
  set zc := FlockComplete.Replay.Zc.out t.m (zcZ s c r) tr with hzc
  set lc := FlockComplete.Replay.Lc.out t.circuitFold t.m tr zc (lcZ s t z c r) with hlc
  set A := _root_.Flock.abcClaims t.m t.c.kLog zc lc with hA
  have hA2 : A.size = 2 := rfl
  set L := repAt s r.val + 3 + (t.m - 6) + 3 + (t.c.kLog - 6) with hL
  set cs := FlockComplete.Replay.Rs.coinsAt (liveAnswers s c.2) L (2 + extras.size) with hcs
  have hsws : swsZ s t c w cell r.val extras = FlockComplete.Replay.Rs.sws (A ++ extras) cs := by
    unfold swsZ
    rw [stZ_setup]
    rfl
  have hcl : (A ++ extras).size = 2 + extras.size := by rw [Array.size_append, hA2]
  have hsize : (swsZ s t c w cell r.val extras).size = 2 + 2 * t.regions.size := by
    rw [hsws]
    simp [FlockComplete.Replay.Rs.sws, hcl, hesz, Nat.mul_comm]
  have hsw : ∀ k < (swsZ s t c w cell r.val extras).size, (swsZ s t c w cell r.val extras)[k]! =
      { gamma := (FlockComplete.Replay.Rs.gamma cs (A ++ extras).size)[k]!, rpp := cs.rpp k,
        z := (A ++ extras)[k]!.x.extract 1 (A ++ extras)[k]!.x.size } := by
    intro k hk
    rw [hsws] at hk ⊢
    have hk' : k < (A ++ extras).size := by simpa [FlockComplete.Replay.Rs.sws] using hk
    rw [FlockComplete.Replay.Rs.sws, FlockSoundness.Refine.getElem!_range_map _ hk', FlockComplete.Replay.Rs.perClaim,
      FlockComplete.Replay.pushes_get _ _ k hk']
  have hk6 : 6 ≤ t.c.kLog := z.wf.1.hk6
  have hkm : t.c.kLog ≤ t.m := z.wf.1.hk
  have hA0 : (A[0]!).x.size = t.m - 6 := by
    show ((FlockComplete.Replay.pushes (lcZ s t z c r).τ (t.circuitFold.kLog - 6)).reverse ++
      (FlockComplete.Replay.pushes (zcZ s c r).ρ (t.m - 6)).extract (t.c.kLog - 6) (t.m - 6)).size = t.m - 6
    rw [Array.size_append, Array.size_reverse, FlockComplete.Replay.pushes_size, Array.size_extract,
      FlockComplete.Replay.pushes_size, Nat.min_self]
    have hfk : t.circuitFold.kLog = t.c.kLog := rfl
    omega
  have hA1 : (A[1]!).x.size = t.m - 6 := FlockComplete.Replay.Zc.r_size t.m (by omega) (zcZ s c r)
  have hx6 : ∀ k < (A ++ extras).size, ((A ++ extras)[k]!).x.size = t.m - 6 := by
    intro k hk
    rcases Nat.lt_or_ge k 2 with hk2 | hk2
    · rw [FlockComplete.Replay.get_left (show k < A.size by rw [hA2]; exact hk2)]
      interval_cases k
      · exact hA0
      · exact hA1
    · rw [FlockComplete.Replay.get_right (show A.size ≤ k by rw [hA2]; omega), hA2]
      exact (hpt (k - 2) (by rw [hcl, hesz] at hk; omega)).1
  have hmL : (stZ t).m = t.m := by rw [stZ_setup]; rfl
  have hrpp : ∀ k < (swsZ s t c w cell r.val extras).size, ((swsZ s t c w cell r.val extras)[k]!).rpp.size = 7 := by
    intro k hk
    rw [hsw k hk]
    simp [FlockComplete.Replay.Rs.Challenges.rpp]
  have hz : ∀ k < (swsZ s t c w cell r.val extras).size,
      ((swsZ s t c w cell r.val extras)[k]!).z.size = (stZ t).m - 7 := by
    intro k hk
    have hk' : k < (A ++ extras).size := by rw [hcl, hesz]; rw [hsize] at hk; omega
    rw [hsw k hk]
    simp only [Array.size_extract, Nat.min_self, hx6 k hk', hmL]
    omega
  unfold basisZ
  rw [FlockComplete.Replay.Lg.fOf_basisVals _ _ hrpp hz y (by rw [hmL]; exact hy)]
  unfold Composed.openB
  symm
  refine Fintype.sum_equiv (finCongr hsize) _ _ fun k => ?_
  have hk : k.val < (A ++ extras).size := by
    have := lt_of_lt_of_eq k.isLt hsize
    rw [hcl, hesz]
    omega
  rw [hsw k.val k.isLt]
  refine congrArg₂ (· * ·) ?_ (congrArg₂ (FlockSoundness.Model.phi FlockSoundness.execArith) ?_ ?_)
  · have hslot : L + (2 + extras.size) = repAt s r.val + (ligOff s t (fun _ => 0) - 1) := by
      unfold ligOff
      rw [z.hz]
      dsimp only
      rw [hL, hesz]
      unfold FlockComplete.piopRoundsZk
      rw [hp2]
      omega
    show FlockSoundness.Refine.fOf (FlockComplete.Replay.Rs.gamma cs (A ++ extras).size)[k.val]! =
      FlockSoundness.Refine.fOf (liveCoin s c.2 (repAt s r.val + (ligOff s t (fun _ => 0) - 1)) k.val)
    unfold FlockComplete.Replay.Rs.gamma
    rw [FlockSoundness.Refine.getElem!_range_map _ hk, hcs]
    show FlockSoundness.Refine.fOf (liveCoin s c.2 (L + (2 + extras.size)) k.val) = _
    rw [hslot]
  · funext i
    show FlockSoundness.Refine.fOf (cs.rpp k.val)[i.val]! = FlockSoundness.Refine.fOf (liveCoin s c.2
      (repAt s r.val + (6 + (t.m - 6) + (t.c.kLog - 6) + k.val)) i.val)
    unfold FlockComplete.Replay.Rs.Challenges.rpp
    rw [FlockSoundness.Refine.getElem!_range_map _ i.isLt, hcs]
    show FlockSoundness.Refine.fOf (liveCoin s c.2 (L + k.val) i.val) = _
    rw [hL, show repAt s r.val + 3 + (t.m - 6) + 3 + (t.c.kLog - 6) + k.val =
      repAt s r.val + (6 + (t.m - 6) + (t.c.kLog - 6) + k.val) by omega]
  · refine eqAt_congr_finZ' (by rw [hmL]; rfl) _ _ (fun i ha hb => ?_) y
    show FlockSoundness.Refine.fOf ((A ++ extras)[k.val]!.x.extract 1 (A ++ extras)[k.val]!.x.size)[i]! =
      Composed.claimX z.table t (czZk s t z.table c) r k.val ⟨i, hb⟩
    have hb' : i + 1 < t.m - 6 := by
      have : z.table.S.m = t.m := rfl
      omega
    rw [extract_one_getZ _ (by rw [hx6 _ hk]; exact hb')]
    rcases Nat.lt_or_ge k.val 2 with hk2 | hk2
    · rw [FlockComplete.Replay.get_left (show k.val < A.size by rw [hA2]; exact hk2)]
      unfold Composed.claimX
      by_cases h0 : k.val = 0
      · rw [h0, ite_eq_left rfl]
        show _ = Composed.abX z.table t (czZk s t z.table c) r (i + 1)
        rw [← Composed.abTail z.table t (czZk s t z.table c) r rfl rfl (i + 1) hb']
        have e : (A[0]!).x = (Composed.Lincheck.lcAbClaim z.table.S.m z.table.S.kLog
            (Composed.rhoF z.table t (czZk s t z.table c) r)
            (Composed.tsF z.table t (czZk s t z.table c) r)
            ((czZk s t z.table c).rest.rPrime r)).x := by
          rw [rhoF_outZ z c r tr, tsF_lcZ z c r]
          rfl
        rw [e]
      · have h1 : k.val = 1 := by omega
        rw [h1, ite_eq_right (by decide), ite_eq_left rfl]
        show _ = Composed.zcReq z.table t (czZk s t z.table c) r (i + 1)
        rw [← Composed.cTail z.table t (czZk s t z.table c) r rfl (i + 1) hb', rF_czZk z c r]
        rfl
    · rw [FlockComplete.Replay.get_right (show A.size ≤ k.val by rw [hA2]; omega), hA2]
      have hkr : k.val - 2 < 2 * t.regions.size := by
        have := lt_of_lt_of_eq k.isLt hsize
        omega
      obtain ⟨hsz, hpt⟩ := hpt (k.val - 2) hkr
      unfold Composed.claimX
      rw [ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left hkr, ← hpt]
      refine congrArg FlockSoundness.Refine.fOf ?_
      show _ = (extras[k.val - 2]!.x.extract 1).toList.getD i 0
      rw [List.getD_eq_getElem _ _ (by simp only [Array.length_toList, Array.size_extract]; omega),
        Array.getElem_toList, Array.getElem_extract, getElem!_pos _ (i + 1) (by omega)]
      congr 1
      omega

/-! ## Level 0's lane rounds -/

/-- **The model's lane challenges are `chS`'s** at Core's coins from `p0Z`. -/
theorem laneCh_chSZ (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) :
    ∀ i < z.sch.k0, Composed.laneCh z.table t (czZk s t z.table c) r i =
      FlockSoundness.Refine.gOf (FlockComplete.LigLock.chS (liveCoin s c.2) (p0Z s t r.val) i) := by
  intro i hi
  unfold Composed.laneCh Composed.seqOf
  split_ifs with h
  · show FlockLevel3.GF256.of ((czZk s t z.table c).rest.lane r ⟨i, h⟩) = _
    rw [lane_czZk z c r i h]
  · exact absurd hi h

/-- **The model's lane tables `f` are `tabS`'s**, from the packed honest trace. -/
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
  have hsz : (tabLZ t w cell).size = 2 ^ (t.m - 7) := by
    unfold tabLZ
    rw [FlockComplete.JsonRT.packed_size, hmL]
  refine fold_gvZ (by omega) _ _ _ _ (fun _ => rfl) (fun _ => rfl) (laneCh_chSZ z c r)
    ((FlockComplete.Replay.Lg.embedF_size _).trans hsz) fun y hy => ?_
  show FlockLevel3.embed (Composed.wordOf (zwZ s t z c w cell) y) =
    FlockComplete.Replay.Lg.gv (FlockComplete.embedF (tabLZ t w cell)) y
  rw [FlockComplete.Replay.Lg.gv_embedF _ (by rw [hsz]; exact hy)]
  refine congrArg FlockLevel3.embed ?_
  unfold tabLZ
  rw [hmL]
  exact FlockComplete.wordOf_packed _ _ (zwZ_trace z c w cell) hy hM7

/-- **The model's lane bases `B` are `wS`'s**, from the basis plus the out-of-domain term (`openB_basisZ`,
`eqAt_oodPointZ`). -/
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
  obtain ⟨-, -, -, -, -, hk7⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  obtain ⟨-, -, hsm, -, -, hdim, -⟩ := FlockSoundness.Discharge.ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hn7, -⟩ := hdim
  have hm : z.table.S.m = t.m := rfl
  have hbsz : (basisZ s t c w cell r extras).size = 2 ^ (t.m - 7) := by
    unfold basisZ
    simp only [FlockComplete.basisVals, Array.size_map, Array.size_range]
    rw [hmL]
  have hzs : (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val) z.sch.n).size = t.m - 7 := by
    simp only [FlockComplete.LigLock.zS, Array.size_map, Array.size_range]
    omega
  have hesz : (_root_.Flock.eqTable (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val) z.sch.n)).size =
      2 ^ (t.m - 7) := by
    rw [FlockLevel3.eqTable_size, hzs]
  refine fold_gvZ (by omega) _ _ _ _ (fun _ => rfl) (fun _ => rfl) (laneCh_chSZ z c r)
    ((FlockComplete.Replay.Lg.addScaled_size _ _ _).trans ((FlockComplete.Replay.Lg.embedF_size _).trans hbsz))
    fun y hy => ?_
  show Composed.laneB0 z.table t (czZk s t z.table c) r y =
    FlockComplete.Replay.Lg.gv (FlockComplete.addScaled (FlockComplete.embedF (basisZ s t c w cell r extras))
      (FlockComplete.embedF (_root_.Flock.eqTable (FlockComplete.LigLock.zS (liveCoin s c.2) (p0Z s t r.val)
        z.sch.n))) (liveCoin s c.2 (p0Z s t r.val + 1) 0)) y
  rw [FlockComplete.Replay.Lg.gv_addScaled _ _ _ (by rw [FlockComplete.Replay.Lg.embedF_size, hbsz]; exact hy),
    FlockComplete.Replay.Lg.gv_embedF _ (by rw [hbsz]; exact hy),
    FlockComplete.Replay.Lg.gv_embedF _ (by rw [hesz]; exact hy), ← openB_basisZ hc z c w cell r he y hy]
  unfold Composed.laneB0
  refine congrArg₂ (· + ·) rfl ?_
  have hn1 : (Composed.layOf z.table t).nOod0 = 1 := rfl
  rw [Fintype.sum_eq_single ⟨0, by rw [hn1]; omega⟩ fun i hi =>
    absurd (Fin.ext (show i.val = 0 by have := i.isLt; omega)) hi]
  refine (mul_comm _ _).trans (congrArg₂ (· * ·) (congrArg FlockLevel3.embed ?_) (congrArg FlockLevel3.embed ?_))
  · exact eqAt_oodPointZ z c r hy
  · show FlockSoundness.Refine.fOf (ligCoin s t c.2 r.val (fun _ => 1) 0) = _
    rw [ligCoin_p0Z z]

/-- **Lane round `i`'s message at Core's coins**: the model's (`Composed.laneMsg`) is the round polynomial of `tabS`
and `wS` after the first `i` lane challenges. -/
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
          (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i)).2 := by
  obtain ⟨-, -, -, -, -, hk7⟩ := Claims.ZKMal.Masked.zkLevel0 z.hz
  have hm : z.table.S.m = t.m := rfl
  obtain ⟨htsz, hF⟩ := laneF_tabSZ z c w cell r i hi.le
  obtain ⟨-, hB⟩ := laneB_wSZ hc z c w cell r he i hi.le
  obtain ⟨g1, g2⟩ := FlockComplete.Replay.Lg.gOf_roundPoly
    (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i)
    (FlockComplete.LigLock.wS (liveCoin s c.2) (p0Z s t r.val) (basisZ s t c w cell r extras) z.sch.n i)
  have hp : 2 ^ (t.m - 7 - i) = 2 * 2 ^ (z.table.S.m - 7 - i - 1) := by
    rw [← pow_succ']
    congr 1
    omega
  have hh : (FlockComplete.LigLock.tabS (liveCoin s c.2) (p0Z s t r.val) (tabLZ t w cell) i).size / 2 =
      2 ^ (z.table.S.m - 7 - i - 1) := by
    rw [htsz, hp]
    omega
  rw [hh] at g1 g2
  refine ⟨?_, ?_⟩
  · rw [g1]
    unfold Composed.laneMsg
    dsimp only
    refine Finset.sum_congr rfl fun y hy => ?_
    rw [Finset.mem_range] at hy
    rw [hF (2 * y) (by omega), hB (2 * y) (by omega)]
  · rw [g2]
    unfold Composed.laneMsg
    dsimp only
    refine Finset.sum_congr rfl fun y hy => ?_
    rw [Finset.mem_range] at hy
    rw [hF (2 * y) (by omega), hF (2 * y + 1) (by omega), hB (2 * y) (by omega), hB (2 * y + 1) (by omega),
      add_comm (FlockComplete.Replay.Lg.gv _ (2 * y + 1)), add_comm (FlockComplete.Replay.Lg.gv _ (2 * y + 1))]

/-! ## `LigMsgZ` and `LigSumsZ` -/

/-- **Level 0's lane messages at Core's coins**: each masked message is the round polynomial of `tabS` and `wS` plus its
pads (the deployed `ligMsgE`). -/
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
  exact Prod.ext (congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) (mk_val_eqZ (e1.trans q1)))
    (congrArg (· + (⟨_, _⟩ : _root_.Flock.F256)) (mk_val_eqZ (e2.trans q2)))

/-- **Level 0's pair's sums at Core's coins**: the folded weight's products with the cell's extra lanes, plus their pads
(the deployed `ligSumsE`). -/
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
    apply mk_val_eqZ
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

/-! ## `SrcLigZ` -/

/-- **`SrcLigZ` at the reading's levels ≥ 1 salts** (`ReadHiZ`): the six values of level 0's opening at Core's
coins. -/
theorem srcLigZ_of_hi {z : ZkHidden.ZkTab t} (hH : ReadHiZ s t z) : SrcLigZ s t z :=
  srcLigZ_of_fields (ligOodZ z) (ligMsgZ z) (ligSumsZ z) (ligY1Z z) (ligYbarZ z) (ligSaltZ hH)

end FlockArgument.Masked
