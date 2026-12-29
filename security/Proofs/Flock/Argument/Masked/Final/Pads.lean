import Proofs.Flock.Argument.Masked.Final.L0
import Proofs.Flock.Claims.ZK.FinPads

/-!
# The final return's pads

`repPadsZ`: the pads' opened columns and salts read from the source are the honest repetition's. The source
holds the honest values at the model's opened positions (`srcZk_pads`), and Core's coins query only those (`padsAt_any`).
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The pads code's length is the one the honest pads commitment has at `layZ`. -/
theorem padNOf_layZ (z : ZkHidden.ZkTab t) :
    Composed.padNOf z.table t =
      ((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE := by
  rw [layZ_eq]
  rfl

/-- The source's pads columns and salt at an opened position are the codes of the honest pads and the tape's salt, where
the model admits Core's coins. -/
theorem srcZk_pads (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) (r : Fin 2)
    (a : Fin (tabZk z.table t).z.nQ) :
    ((srcZk s t z c w cell 0).rep r.val).ch (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        _root_.Flock.Zk.codeAt ((padsZ t z cell r.val).h ++ (padsZ t z cell r.val).padH)
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val ∧
      ((srcZk s t z c w cell 0).rep r.val).cm (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        _root_.Flock.Zk.codeAt ((padsZ t z cell r.val).mu ++ (padsZ t z cell r.val).padMu)
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val ∧
      ((srcZk s t z c w cell 0).rep r.val).padSalt (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val =
        FlockComplete.fitBytes 192 ((maskTape cell).innerSalt 0 r.val
          (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val) := by
  have key := Claims.ZKMal.Masked.viewPads_any Claims.ZKMal.Masked.PE z (fun _ => cell) (T := maskTape cell)
    rfl ⟨0, by decide⟩ (czZk s t z.table c) (witZk z.table t w) r a
  have hlay : layZ t z = _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 := layZ_eq t z
  have hat : ∀ {α : Type} (d : α) (f : Fin (tabZk z.table t).z.nQ → α),
      atPC z.table t (czZk s t z.table c) r d f
        (((tabZk z.table t).T (czZk s t z.table c)).sP r (.inl a)).val = f a := fun d f => by
    unfold atPC
    simp only [Fin.isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply]
  have hv : oZk s t z c w cell = .inl (((tabZk z.table t).T (czZk s t z.table c)).viewExe (witZk z.table t w)
      (cellRandZk z c cell).1 (cellRandZk z c cell).2) := by
    unfold oZk outExe
    rw [ite_eq_left hA]
  unfold srcZk
  rw [hv]
  show ((tabSrcViewC z.table t _ _ 0).rep r.val).ch _ = _ ∧ ((tabSrcViewC z.table t _ _ 0).rep r.val).cm _ = _ ∧
    ((tabSrcViewC z.table t _ _ 0).rep r.val).padSalt _ = _
  unfold tabSrcViewC
  rw [ite_eq_left rfl]
  dsimp only
  rw [dite_eq_left r.isLt]
  dsimp only
  rw [hat, hat, hat]
  simp only [Fin.eta, padsZ, hlay]
  unfold cellRandZk
  with_reducible exact ⟨key.1, key.2.1, key.2.2⟩

set_option maxHeartbeats 1000000 in
/-- The pads' opened columns and salts read from the source are the honest repetition's. -/
theorem repPadsZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) (r : Fin 2)
    {dom : ByteArray} {cm cmC : FlockComplete.Commit} {ic : FlockComplete.InnerCommit}
    {extras : Array _root_.Flock.Claim} (hic : commitPadsZ Claims.ZKMal.Masked.hsV z cell r.val = .ok ic)
    (hex : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg} (hl : l.size = repAt s r.val) {p tC q tP l'}
    (hp : ((repCZ s z c w cell (answerCounts s).length r.val dom cmC extras (fillPZ s t z c w cell r.val ic)).run
      (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (p, tC), l'))
    (hq : ((repHZ s z c w cell (answerCounts s).length r.val dom cm extras ic).run
      (_root_.Flock.Transcript.init #[] dom)).go l = (.ok (q, tP), l')) :
    p.inner.opened = q.inner.opened ∧ p.inner.salts = q.inner.salts := by
  have hA := admitsZ_of hc z c hn
  unfold repCZ at hp
  unfold repHZ at hq
  have hPC := FlockComplete.repCut_padsAt (liveCoin s c.2) (answerCounts s).length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hp
  have hPP := FlockComplete.repPZk_padsAt (liveCoin s c.2) (answerCounts s).length _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    _ _ _ _ _ _ _ hq
  obtain ⟨-, -, hsm, hk0, -, ⟨hn7, hL2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hm := (srcPiopZ hc z c w cell hn r hex).1
  have hnz : z.sch.n ≠ 0 := by have := stZ_m t; rw [hn7, hsm]; omega
  obtain ⟨hl3, -, -, -⟩ := FlockComplete.repPZk_exact (hm := hm) (hn := hnz) (hk0 := hk0) (hL := hL2)
    (hq := fun i hi => (hlv i hi).q_ne_zero)
    (h := Claims.ZKMal.Masked.FinRep.repPZk_cut (coin := liveCoin s c.2) (n := (answerCounts s).length)
      (fun _ => rfl) _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ (_root_.Flock.Transcript.init #[] dom) l _ l' hq)
  have hslot : l'.size - 1 = repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 3) := by
    rw [hl3, hl, piopZk_roundsZ z hex]
    unfold ligOff Claims.ZKMal.Masked.innerOff
    rw [z.hz]
    dsimp only
    omega
  have hpH : ((padsZ t z cell r.val).h ++ (padsZ t z cell r.val).padH).size = (layZ t z).len + _root_.Flock.Zk.K_PAD := by
    rw [Array.size_append, FlockComplete.padsOf_size]
    simp [FlockComplete.padsOf]
  obtain ⟨hch, hcm⟩ := FlockComplete.Replay.innerCommitP_rows hic
  have hsl := FlockComplete.innerCommitP_salts hic
  rw [hpH, ← padNOf_layZ] at hch hcm hsl
  refine Claims.ZKMal.Masked.padsAt_any _ z (czZk s t z.table c) r (fun e => by rw [hslot]; rfl)
    (by rw [padNOf_layZ]; rfl) (by rw [padNOf_layZ]; rfl) (by rw [padNOf_layZ]; rfl) hch hcm hsl
    (fun a => ?_) hPC hPP
  set_option maxRecDepth 8000 in exact srcZk_pads z c w cell hA r a

end FlockArgument.Masked
