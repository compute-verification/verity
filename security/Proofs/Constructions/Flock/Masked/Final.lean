module

public import Proofs.Constructions.Flock.Masked.Final.L0
public import Proofs.Constructions.Flock.Masked.Final.Pads
public import Proofs.Flock.Claims.ZK.FinTau

/-!
# The two sessions return the same

`finZ`: with no refusal seen in the whole run, the session read from the simulator's source returns the honest session's
record and proof files. What only the final message reads is compared field by field in `repZ_eq`.
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession FlockSoundness.ZK
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The source's `τ` salt is the honest pads' at an admitted coin. -/
theorem tauSaltZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) {r : ℕ} (hr : r < 2) :
    ((srcZk s t z c w cell 0).rep r).tauSalt = (padsZ t z cell r).tauSalt := by
  rw [srcZk_view z c w cell (admitsZ_of hc z c hn)]
  simp only [tabSrcViewC, ↓reduceIte, hr, ↓reduceDIte]
  show ZkView.saltBytes (cell.2.1.2.2 ⟨r, hr⟩) = FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty
    (fun r => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.2 r)) r)
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ hr,
    Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.saltBytes_size _)]

/-- The source's `τ` is the view's at an admitted coin. -/
theorem srcZk_tau (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) {r : ℕ} (hr : r < 2) :
    ((srcZk s t z c w cell 0).rep r).tau = FlockLevel3.GF128.val ((vZk s t z c w cell).tau ⟨r, hr⟩) := by
  rw [srcZk_view z c w cell (admitsZ_of hc z c hn)]
  simp only [tabSrcViewC, ↓reduceIte, hr, ↓reduceDIte]

/-- With no refusal seen in the run, a repetition read from the source is the honest one: they agree up to `eraseZ`, and
so do `τ`, its salt, level 0's opening and the pads' opening, which it forgets. -/
theorem repZ_eq (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w) (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) {k : ℕ} (hk : k < 2)
    (dom : ByteArray) {cm : FlockComplete.Commit} {ic : FlockComplete.InnerCommit} {extras : Array _root_.Flock.Claim}
    (hex : (stZ t).extra (ptsLZ s c.2) = .ok extras) {l : Array Hash.Msg}
    (hcm : commitHZ Claims.ZKMal.Masked.hsV z w cell = .ok cm)
    (hic : commitPadsZ Claims.ZKMal.Masked.hsV z cell k = .ok ic) (hl : l.size = repAt s k) :
    ((repCZ s z c w cell (answerCounts s).length k dom (fill0Z s t z c w cell cm) extras
        (fillPZ s t z c w cell k ic)).run (_root_.Flock.Transcript.init #[] dom)).go l =
      ((repHZ s z c w cell (answerCounts s).length k dom cm extras ic).run
        (_root_.Flock.Transcript.init #[] dom)).go l := by
  have h := repZ_filled hc z hw c cell hn hk dom hex hcm hic hl
  rw [StateT.run_map, StateT.run_map, Claims.ZKMal.Masked.go_map, Claims.ZKMal.Masked.go_map] at h
  refine Claims.ZKMal.Masked.eq_of_go_eraseZ h fun p q tr l' hp hq _ => ?_
  obtain ⟨h1, h2⟩ := repL0Z hc z c w cell hn ⟨k, hk⟩ hcm hex hl hp hq
  obtain ⟨h5, h6⟩ := repPadsZ hc z c w cell hn ⟨k, hk⟩ hic hex hl hp hq
  unfold repCZ at hp
  unfold repHZ at hq
  refine ⟨h1, h2, ?_, ?_, h5, h6⟩
  · have e := Claims.ZKMal.Masked.FinTau.run_map_ok (fun z => z.inner) hq
    rw [Claims.ZKMal.Masked.FinTau.repPZk_map_inner] at e
    obtain ⟨o, t₁, l₁, h₁, h₂⟩ := Claims.ZKMal.Masked.FinTau.runT_bind_ok e
    rw [Claims.ZKMal.Masked.FinRep.field_of_map (fun z => z.inner.tau)
        (Claims.ZKMal.Masked.FinRep.repCut_map_tau _ _ _ _ _ _ _ _ _ _ _ _) hp,
      (Claims.ZKMal.Masked.FinTau.innerP_cut_tau h₂).2, srcTauValZ hc z c w cell ⟨k, hk⟩ hex hl h₁,
      srcZk_tau hc z c w cell hn hk]
  · rw [Claims.ZKMal.Masked.FinRep.tauSalt_of_map (Claims.ZKMal.Masked.FinRep.repCut_map_tauSalt _ _ _ _ _ _ _ _ _ _ _ _) hp,
      Claims.ZKMal.Masked.FinRep.tauSalt_of_map
        (Claims.ZKMal.Masked.FinRep.repPZk_map_tauSalt _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) hq]
    exact tauSaltZ hc z c w cell hn hk

/-- Where Core's coins show no refusal, the reading's session returns the honest session's record and proof files. -/
theorem finZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) {w : Claims.Flock.Wit} (hw : Traced t w) (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) :
    (cutZ s t z c w cell (answerCounts s).length).1.toOption = (honRun s t c w cell).1.toOption := by
  rw [honRun_eq_runZ hc]
  refine (sessionBothZ hc z c cell (answerCounts s).length True
    fun k hk dom cm ic extras l hcm hic hex hl => ?_).2 trivial
  rw [repZ_eq hc z hw c cell hn hk dom hex hcm hic hl]
  exact both_mono (Claims.ZKMal.Masked.both_rfl _ _) fun _ _ _ h =>
    ⟨congrArg Prod.snd h.1, fun _ => congrArg Prod.fst h.1⟩

end FlockArgument.Masked
