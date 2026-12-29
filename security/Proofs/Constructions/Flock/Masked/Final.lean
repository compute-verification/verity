import Proofs.Constructions.Flock.Masked.Assemble
import Proofs.Constructions.Flock.Masked.Sources.Inner
import Proofs.Flock.Claims.ZK.FinTau

/-!
# The two sessions return the same

`finZ_of`: with no refusal seen in the whole run, the session read from the simulator's source returns the honest
session's record and proof files (`FinZ`), given Ligerito's values in the source and the agreement of the opened rows,
columns and salts, which only the final message reads.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession FlockSoundness.ZK
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- Every check is seen within Core's rounds: each repetition's checks come before its last round. -/
theorem guardSlotZ_le (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (r : Fin 2) (p : Session.Phase) :
    guardSlotZ s t r.val p ≤ (answerCounts s).length := by
  obtain ⟨a0, a1, a2, a3⟩ := slotsZ hc z r.val
  have hN : (answerCounts s).length = 1 + 2 * s.schedule.plan.length := by
    simp only [answerCounts, List.length_cons, List.length_map, rounds_length]
    omega
  have hr : repAt s r.val ≤ repAt s 0 + s.schedule.plan.length := by
    unfold repAt
    rcases r with ⟨_ | _ | _, hr⟩ <;> simp at hr ⊢
  have h1 : repAt s 1 = repAt s 0 + s.schedule.plan.length := by unfold repAt; omega
  have h0 : repAt s 0 = 1 := by unfold repAt; omega
  cases p <;> simp only [guardSlotZ, rankSlotZ] at a0 a1 ⊢ <;> omega

/-- The honest session is its run stopped at Core's last round. -/
theorem honRun_eq_runZ (hc : CtxZ s t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : honRun s t c w cell = runZ s t c w cell (answerCounts s).length := by
  obtain ⟨-, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
  have hsz : (honRun s t c w cell).2.size ≤ (answerCounts s).length := by
    have := hfit (liveAnswers s c.2) (maskWZ t w cell) (maskTape cell)
    simp only [answerCounts, List.length_cons, List.length_map]
    unfold honRun
    omega
  exact couple_eq_of_size (honest_couple hc c w cell (by simp [answerCounts])) hsz

/-- With no refusal seen in the run, the model admits Core's coins. -/
theorem admitsZ_of (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) :
    (tabZk z.table t).Admits (czZk s t z.table c) := by
  have hS := fun r p => guardSlotZ_le hc z r p
  refine ⟨fun r => ?_, ?_, fun r => ?_, fun r x hx => ?_⟩
  · have h := hS r .inner
    simp only [guardSlotZ] at h
    by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inr ⟨(betaOff s t).getD 0,
      by rw [betaOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_true_of_not_eq_false hb⟩)⟩)
  · have h := hS 1 .opening
    have h0 := hS 0 .opening
    simp only [guardSlotZ, Fin.val_one, Fin.val_zero] at h h0
    have hok : FlockComplete.MaskRank.maskRankOk (ptsZ s t c.2 0 ++ ptsZ s t c.2 1) (Composed.maskWordsOf t) = true := by
      by_contra hb
      exact hn (.inr ⟨1, by norm_num, .inl ⟨h0, h, by simpa using Bool.eq_false_iff.2 hb⟩⟩)
    exact Claims.ZKMal.Masked.maskRankOk_compose rfl (pointsOf_czZk z c) hok
  · have h := hS r .restart
    simp only [guardSlotZ] at h
    by_contra hb
    exact hn (.inr ⟨r.val, r.isLt, .inr (.inl ⟨(rhoOff s t).getD 0,
      by rw [rhoOff_eq (s := s) z.hz]; rfl, by omega, Bool.eq_false_iff.2 hb⟩)⟩)
  · have h := hS r .opening
    obtain ⟨a0, -, -, -⟩ := slotsZ hc z r.val
    simp only [guardSlotZ] at h
    obtain ⟨⟨i, hi⟩, rfl⟩ := List.mem_ofFn.1 hx
    rw [(czZk_reads s t z.table c r).2.2]
    exact outer_ne_oneZ hn r (by omega) i hi

/-- At an admitted coin the source is the view's. -/
theorem srcZk_view (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) :
    srcZk s t z c w cell = tabSrcViewC z.table t (czZk s t z.table c) (vZk s t z c w cell) := by
  unfold srcZk oZk outExe
  rw [ite_eq_left_of_eq_true _ _ (eq_true hA)]
  rfl

/-- With no refusal seen before Core's last round, the reading's session stopped there returns the honest session's
record and proof files, or neither returns. -/
def SimFinZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ RefBeforeZ s t c.2 (answerCounts s).length →
      (cutZ s t z c w cell (answerCounts s).length).1.toOption = (runZ s t c w cell (answerCounts s).length).1.toOption

/-- `FinZ` from the stopped runs. -/
theorem finZ_of_sim {z : ZkHidden.ZkTab t} (h : SimFinZ s t z) : FinZ s t z := by
  intro hc w hw c cell hn
  rw [cutRun_eq, honRun_eq_runZ hc]
  exact h hc w hw c cell hn

/-- Repetition `r` read from the source, answered by Core's coins to the last round, at the given commitments and extra
claims, from a fresh transcript. -/
noncomputable def repCZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (dom : ByteArray) (cm : FlockComplete.Commit)
    (extras : Array _root_.Flock.Claim) (ic : FlockComplete.InnerCommit) :
    FlockComplete.PS (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) :=
  (FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length) Claims.ZKMal.Masked.hsE
    (stZ t) z.sch r dom cm extras ic ((srcZk s t z c w cell 0).rep r) (priorZ s t c.2 r)
    (FlockComplete.MaskRank.masksOf #[t])[0]!).run (_root_.Flock.Transcript.init #[] dom)

/-- The honest repetition `r`, answered by Core's coins to the last round, at the given commitments and extra claims,
from a fresh transcript. -/
noncomputable def repHZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (dom : ByteArray) (cm : FlockComplete.Commit)
    (extras : Array _root_.Flock.Claim) (ic : FlockComplete.InnerCommit) :
    FlockComplete.PS (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) :=
  (FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length) Claims.ZKMal.Masked.hsE
    (stZ t) z.sch z.tPad r dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm extras
    (padsZ t z cell r) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r)
    ((maskTape cell).nonce 0 r) (priorZ s t c.2 r) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
    (_root_.Flock.Transcript.init #[] dom)

/-- What a repetition runs in: a fitted setting, a satisfying witness, no refusal seen in the run, the honest
commitments, the extra claims at the link points, and a history at the repetition's first round. -/
def RepCtxZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (w : Claims.Flock.Wit) (c : Message × Live s)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (cm0 : FlockComplete.Commit) (extras : Array _root_.Flock.Claim)
    (ic : FlockComplete.InnerCommit) (l : Array Hash.Msg) : Prop :=
  CtxZ s t ∧ Traced t w ∧ ¬ RefBeforeZ s t c.2 (answerCounts s).length ∧ r < 2 ∧
    FlockComplete.commitPZk Claims.ZKMal.Masked.hsV (stZ t).merkle (z.sch.levels.getD 0 default) z.tPad
      (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
      ((maskTape cell).salt 0 0 0) = .ok cm0 ∧
    FlockComplete.innerCommitP Claims.ZKMal.Masked.hsV (padsZ t z cell r) ((maskTape cell).innerSalt 0 r) = .ok ic ∧
    (stZ t).extra (ptsLZ s c.2) = .ok extras ∧ l.size = repAt s r

/-- A repetition's run with its proof erased (`eraseZ`). -/
def eraseRunZ (A : Except String (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) × Array Hash.Msg) :
    Except String (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) × Array Hash.Msg :=
  (A.1.map fun p => (FlockComplete.eraseZ p.1, p.2), A.2)

/-- The repetition read from the source runs as the honest one up to `eraseZ`. -/
def RepErasedZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    eraseRunZ ((repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l) =
      eraseRunZ ((repHZ s t z c w cell r dom cm0 extras ic).go l)

/-- A repetition read from the source is the honest one. -/
def RepEqZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    (repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l =
      (repHZ s t z c w cell r dom cm0 extras ic).go l

/-- The reading's session returns what the honest session returns, where its repetitions are the honest ones. -/
def WalkZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  SrcCommitZ s t z → RepEqZ s t z → SimFinZ s t z

theorem walkZ (z : ZkHidden.ZkTab t) : WalkZ s t z := by
  intro hC hE hc w hw c cell hn
  refine (sessionBothZ hC hc hw c cell (answerCounts s).length True
    fun k hk dom cm ic extras l hcm hic hex hl => ?_).2 trivial
  have e := hE w c cell k dom cm extras ic l ⟨hc, hw, hn, hk, hcm, hic, hex, hl⟩
  unfold repCZ repHZ at e
  rw [e]
  exact both_mono (Claims.ZKMal.Masked.both_rfl _ _) fun _ _ _ h =>
    ⟨congrArg Prod.snd h.1, fun _ => congrArg Prod.fst h.1⟩

/-- A run's erasure is the erased program's run. -/
theorem eraseRunZ_run (prog : _root_.Flock.TMW FlockComplete.PS _root_.Flock.Zk.ZkProof) (tr : _root_.Flock.Transcript)
    (l : Array Hash.Msg) : eraseRunZ ((prog.run tr).go l) = ((FlockComplete.eraseZ <$> prog).run tr).go l := by
  rw [StateT.run_map, Claims.ZKMal.Masked.go_map]
  unfold eraseRunZ
  rcases (prog.run tr).go l with ⟨r, l'⟩
  cases r <;> rfl

/-- The repetition read from the source runs as the honest one up to `eraseZ`, where the source holds Ligerito's
values. -/
theorem repErasedZ_of {z : ZkHidden.ZkTab t} (hL : SrcLigZ s t z) : RepErasedZ s t z := by
  intro w c cell r dom cm0 extras ic l hC
  obtain ⟨hc, hw, hn, hr, hcm, hic, hex, hl⟩ := hC
  obtain ⟨hcm, hic⟩ := erase_fillZ hc hw c cell hr hcm hic
  unfold repCZ repHZ
  rw [eraseRunZ_run, eraseRunZ_run]
  exact repZ_erased (srcPiopZ z) hL (srcInnerZ z) hc hw c cell hn ⟨r, hr⟩ dom hcm hic hex l hl

/-- Where the repetition read from the source and the honest one both return at one transcript and history, with proofs
equal up to `eraseZ`, their proofs agree in the sense of `P`. -/
def RepAgreeZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t)
    (P : _root_.Flock.Zk.ZkProof → _root_.Flock.Zk.ZkProof → Prop) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    ∀ p q tr l', (repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l =
        (.ok (p, tr), l') →
      (repHZ s t z c w cell r dom cm0 extras ic).go l = (.ok (q, tr), l') →
      FlockComplete.eraseZ p = FlockComplete.eraseZ q → P p q

/-- What `eraseZ` forgets is the same in the repetition read from the source and in the honest one. -/
abbrev RepFinalZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z Claims.ZKMal.Masked.FinalEq

/-- Level 0's opened rows and salts are the same in both repetitions. -/
abbrev RepL0Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z fun p q => p.proof.ligerito.initialProof.rows = q.proof.ligerito.initialProof.rows ∧
    p.proof.ligerito.initialProof.salts = q.proof.ligerito.initialProof.salts

/-- The pads' opened columns and salts are the same in both repetitions. -/
abbrev RepPadsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z fun p q => p.inner.opened = q.inner.opened ∧ p.inner.salts = q.inner.salts

/-- The honest repetition's `τ` is the view's. -/
def RepTauZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    ∀ q tr l', (repHZ s t z c w cell r dom cm0 extras ic).go l = (.ok (q, tr), l') →
      q.inner.tau = ((srcZk s t z c w cell 0).rep r).tau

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

theorem repTauZ (z : ZkHidden.ZkTab t) : RepTauZ s t z := by
  intro w c cell r dom cm0 extras ic l hC q tr l' e
  obtain ⟨hc, hw, hn, hr, -, -, hex, hl⟩ := hC
  unfold repHZ at e
  have e1 := Claims.ZKMal.Masked.FinTau.run_map_ok (fun z => z.inner) e
  rw [Claims.ZKMal.Masked.FinTau.repPZk_map_inner] at e1
  obtain ⟨o, t₁, l₁, h₁, h₂⟩ := Claims.ZKMal.Masked.FinTau.runT_bind_ok e1
  obtain ⟨hlt, htau⟩ := Claims.ZKMal.Masked.FinTau.innerP_cut_tau h₂
  rw [htau, srcTauValZ z hc w hw c cell _ hn ⟨r, hr⟩ dom cm0 ic extras hex l hl o t₁ l₁ h₁ hlt, srcZk_tau hc z c w cell hn hr]

/-- What `eraseZ` forgets is `τ`, its salt, level 0's opening and the pads' opening. -/
theorem repFinalZ_of {z : ZkHidden.ZkTab t} (hT : RepTauZ s t z) (hL : RepL0Z s t z) (hP : RepPadsZ s t z) :
    RepFinalZ s t z := by
  intro w c cell r dom cm0 extras ic l hC p q tr l' hp hq hz
  obtain ⟨h1, h2⟩ := hL w c cell r dom cm0 extras ic l hC p q tr l' hp hq hz
  obtain ⟨h5, h6⟩ := hP w c cell r dom cm0 extras ic l hC p q tr l' hp hq hz
  have hq' := hT w c cell r dom cm0 extras ic l hC q tr l' hq
  obtain ⟨hc, -, hn, hr, -⟩ := hC
  refine ⟨h1, h2, ?_, ?_, h5, h6⟩
  · rw [Claims.ZKMal.Masked.FinRep.field_of_map (fun z => z.inner.tau)
      (Claims.ZKMal.Masked.FinRep.repCut_map_tau _ _ _ _ _ _ _ _ _ _ _ _) hp,
      hq']
  · rw [Claims.ZKMal.Masked.FinRep.tauSalt_of_map (Claims.ZKMal.Masked.FinRep.repCut_map_tauSalt _ _ _ _ _ _ _ _ _ _ _ _) hp,
      Claims.ZKMal.Masked.FinRep.tauSalt_of_map
        (Claims.ZKMal.Masked.FinRep.repPZk_map_tauSalt _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) hq]
    exact tauSaltZ hc z c w cell hn hr

/-- A run is fixed by its erasure and what `eraseZ` forgets. -/
theorem repEqZ_of {z : ZkHidden.ZkTab t} (hN : RepErasedZ s t z) (hF : RepFinalZ s t z) : RepEqZ s t z :=
  fun w c cell r dom cm0 extras ic l hC => Claims.ZKMal.Masked.eq_of_go_eraseZ (hN w c cell r dom cm0 extras ic l hC)
    fun p q tr l' hp hq hz => hF w c cell r dom cm0 extras ic l hC p q tr l' hp hq hz

/-- With no refusal seen the two sessions return the same, given Ligerito's source values and the two openings'
agreement. -/
theorem finZ_of {z : ZkHidden.ZkTab t} (hLig : SrcLigZ s t z) (hL : RepL0Z s t z) (hP : RepPadsZ s t z) :
    FinZ s t z :=
  finZ_of_sim (walkZ z (srcCommitZ z) (repEqZ_of (repErasedZ_of hLig) (repFinalZ_of (repTauZ z) hL hP)))

end FlockArgument.Masked
