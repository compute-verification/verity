import Proofs.Constructions.Flock.Masked.Assemble
import Proofs.Flock.Claims.ZK.FinExe

/-!
# The final return's level 0

`repL0Z`: level 0's opened rows and salts read from the source are the honest repetition's. The positions Core's coins
query are among the model's opened positions (`q0Zk_opened`), where the source holds the honest values.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- `t`'s `--zk` level 0 is a `ZkTab`'s. -/
theorem lv0Zk_eq (z : ZkHidden.ZkTab t) : lv0Zk t = lv0Z z := by
  unfold lv0Zk
  rw [z.hz]

/-- Repetition `r`'s level-0 query positions at Core's coins are opened positions. -/
theorem q0Zk_opened (z : ZkHidden.ZkTab t) (c : Message × Live s) (r : Fin 2) {p : ℕ}
    (hp : p ∈ q0Zk s t c.2 r.val) :
    p < 2 ^ (lv0Z z).d ∧
      ∃ a : Fin (tabZk z.table t).z.nS, (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val = p := by
  have hq : q0Zk s t c.2 r.val = _root_.Flock.positions (lv0Z z)
      ((Array.range (lv0Z z).q).map fun e => ligCoin s t c.2 r.val (fun sch => sch.k0 + 8) e) := by
    unfold q0Zk
    rw [lv0Zk_eq z]
  rw [hq] at hp
  refine Claims.ZKMal.Masked.FinRep.q0_opened_any _ z (czZk s t z.table c) r _ (fun i => ?_) hp
  show (q0Zk s t c.2 r.val)[i.val]! % _ = _
  rw [hq]

/-- `at0C` at an opened position's tree position is its value there. -/
theorem at0C_s0 (z : ZkHidden.ZkTab t) (cz : CoinsZK (tabZk z.table t).Rest) {α : Type} (d : α)
    (f : Fin (tabZk z.table t).z.nS → α) (a : Fin (tabZk z.table t).z.nS) :
    at0C z.table t cz d f (((tabZk z.table t).T cz).s0 (.inl a)).val = f a := by
  unfold at0C
  simp only [Fin.isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply]

/-- The source's level-0 row and salt at an opened position are the honest prover's, where the model admits Core's
coins. -/
theorem srcZk_open0_of (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c))
    (a : Fin (tabZk z.table t).z.nS) :
    (srcZk s t z c w cell 0).row0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val =
        (FlockComplete.encodeRowsZk (lv0Z z) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m)
          ((maskTape cell).extra 0) ((maskTape cell).lanePad 0))[(((tabZk z.table t).T
            (czZk s t z.table c)).s0 (.inl a)).val]! ∧
      (srcZk s t z c w cell 0).salt0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val =
        FlockComplete.fitBytes 192
          ((maskTape cell).salt 0 0 0 (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val) := by
  set T := (tabZk z.table t).T (czZk s t z.table c)
  have e : ZkView.row0 ((vZk s t z c w cell).rows a, (vZk s t z c w cell).xrows a) =
      ZkView.row0 (T.col0At (witZk z.table t w) (readZ z cell).1 (T.s0 (.inl a))) := by
    rw [vZk, cellRandZk_eq]
    unfold ZkView.Coined.col0At
    simp only [Equiv.symm_apply_apply]
    rfl
  have es : (vZk s t z c w cell).salts0 a = (readZ z cell).2.1 (.inl (T.s0 (.inl a))) := by
    rw [vZk, cellRandZk_eq]
    rfl
  rw [srcZk_view z c w cell hA]
  simp only [tabSrcViewC, ↓reduceIte]
  rw [at0C_s0, at0C_s0, e, row0Z, es, salt0_readZ]
  exact ⟨rfl, rfl⟩

/-- Repetition `r`'s level-0 query positions are Ligerito's round `k₀ + 8` after its PIOP rounds. -/
theorem q0Zk_eq (z : ZkHidden.ZkTab t) (ω : Live s) (r : ℕ) {extras : Array _root_.Flock.Claim}
    (he : (stZ t).extra (ptsLZ s ω) = .ok extras) :
    _root_.Flock.positions (lv0Z z) ((Array.range (lv0Z z).q).map
      (liveCoin s ω (repAt s r + (FlockComplete.piopZk (stZ t) extras + z.sch.k0 + 8)))) = q0Zk s t ω r := by
  unfold q0Zk ligCoin repCoin ligOff
  rw [lv0Zk_eq z, z.hz, piopZk_roundsZ z he]
  dsimp only
  congr 2

set_option maxHeartbeats 1000000 in
/-- Level 0's opened rows and salts read from the source are the honest repetition's. -/
theorem repL0Z (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) (r : Fin 2)
    {dom : ByteArray} {cm : FlockComplete.Commit} {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (hcm : commitHZ Claims.ZKMal.Masked.hsV z w cell = .ok cm) (he : (stZ t).extra (ptsLZ s c.2) = .ok extras)
    {l : Array Hash.Msg} (hl : l.size = repAt s r.val) {icC : FlockComplete.InnerCommit} {pC tC lC pP tP lP}
    (hcut : ((repCZ s z c w cell (answerCounts s).length r.val dom (fill0Z s t z c w cell cm) extras icC).run
      (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (pC, tC), lC))
    (hhon : ((repHZ s z c w cell (answerCounts s).length r.val dom cm extras ic).run
      (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (pP, tP), lP)) :
    pC.proof.ligerito.initialProof.rows = pP.proof.ligerito.initialProof.rows ∧
      pC.proof.ligerito.initialProof.salts = pP.proof.ligerito.initialProof.salts := by
  obtain ⟨-, -, hsm, hk0, -, ⟨hn7, hL2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  obtain ⟨hm, hv⟩ := srcPiopZ hc z c w cell hn r he
  have hnz : z.sch.n ≠ 0 := by have := stZ_m t; rw [hn7, hsm]; omega
  unfold repCZ at hcut
  unfold repHZ at hhon
  have hQC := Claims.ZKMal.Masked.FinRep.repCut_open0 (coin := liveCoin s c.2) (resp := liveAnswers s c.2)
    (fun _ => rfl) _root_.Flock.Sha512.hash (stZ t) z.sch r.val dom _ extras icC _ _ _ _ _ hm hnz hk0
    ((hlv 0 (by omega)).q_ne_zero) rfl (by rw [hl]; exact hv) hcut
  have hQP := Claims.ZKMal.Masked.FinRep.repPZk_open0 (liveAnswers s c.2) _root_.Flock.Sha512.hash (stZ t) z.sch
    z.tPad r.val dom _ _ cm extras _ ic _ _ _ _ _ _ hm hnz hk0 hL2 (fun i hi => (hlv i hi).q_ne_zero) rfl
    (Claims.ZKMal.Masked.FinRep.repPZk_cut (coin := liveCoin s c.2) (fun _ => rfl) _ _ _ _ _ _ _ _ _ _ _
      _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] dom) l _ lP hhon)
  have hq : _root_.Flock.positions (lv0Z z) ((Array.range (lv0Z z).q).map
      (FlockComplete.coinOf (liveAnswers s c.2 (l.size + (FlockComplete.piopZk (stZ t) extras + z.sch.k0 + 8))))) =
      q0Zk s t c.2 r.val := by
    rw [hl]
    exact q0Zk_eq z c.2 r.val he
  rw [hq] at hQC hQP
  rw [hQC, hQP]
  refine Claims.ZKMal.Masked.FinRep.openP_congr _ _ fun p hp => ?_
  have hms : (stZ t).merkle.saltBytes = 192 := by
    rw [stZ_setup, show (_root_.Flock.Setup.ofCircuit t).merkle = _ from merkleZ hc]; rfl
  unfold commitHZ FlockComplete.commitPZk at hcm
  obtain ⟨hlt, a, ha⟩ := q0Zk_opened z c r hp
  obtain ⟨hrow, hsalt⟩ := srcZk_open0_of z c w cell (admitsZ_of hc z c hn) a
  rw [ha] at hrow hsalt
  rw [FlockComplete.L0.commitRowsP_rows hcm, Claims.ZKMal.Masked.FinRep.commitRowsP_salts hcm, hms]
  exact ⟨(FlockSoundness.Refine.getElem!_range_map _ hlt).trans hrow, (FlockSoundness.Refine.getElem!_range_map _
    hlt).trans (hsalt.trans (FlockSoundness.Refine.getElem!_range_map
      (fun q => FlockComplete.fitBytes 192 ((maskTape cell).salt 0 0 0 q)) hlt).symm)⟩

end FlockArgument.Masked
