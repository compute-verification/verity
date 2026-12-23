import Proofs.Flock.Argument.Masked.Assemble
import Proofs.Flock.Argument.Masked.Sources.Inner
import Proofs.Flock.Claims.ZK.FinTau

/-!
# The two sessions' returns (`FinZ`)

`FinZ` (`Masked/Point.lean`) is the deployed `SimFin` and `LiveEnd` at our table. With no refusal seen in the whole run
(`¬ RefBeforeZ s t c.2 N`, `N` Core's rounds):

* the honest session is its run stopped at `N` (`honRun_eq_runZ`: it sends at most `N`, `SendsFitZk`), and the
  reading's is by definition (`cutRun_eq`), so `FinZ` is the two stopped runs' returns (`SimFinZ`, `finZ_of_sim`);
* the model admits Core's coins (`admitsZ_of`), so the source is the view's (`srcZk_view`), which keeps level 0's
  opened rows and salts, `τ`, its salt and the pads' opened columns and salts;
* the two runs' returns are the same where each repetition read from the source returns the honest repetition's proof
  (`WalkZ`, the deployed `simFin_of`), at commitments the honest ones with the source's rows, salts and columns
  (`fill0Z`, `fillPZ`: what the source's commitments are, by `SrcCommitZ` and `commit0Cut_leaf0`);
* a repetition read from the source is the honest one (`repEqZ_of`) where it is up to `eraseZ` (`RepErasedZ`, the
  hybrids) and agrees on what `eraseZ` forgets (`RepFinalZ`): `τ`'s salt (`tauSaltZ`), `τ` (`RepTauZ`), level 0's
  opened rows and salts (`RepL0Z`), and the pads' opened columns and salts (`RepPadsZ`) (`repFinalZ_of`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession FlockSoundness.ZK
open Rounds (Message History)

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The counts -/

/-- **Every check is seen within Core's rounds**: each repetition's checks come before its last round. -/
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

/-- **The honest session is its run stopped at Core's last round**: it sends at most `N` (`SendsFitZk`), so the two are
coupled at `N` with nothing past it (`honest_couple`, `couple_eq_of_size`). -/
theorem honRun_eq_runZ (hc : CtxZ s t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : honRun s t c w cell = runZ s t c w cell (answerCounts s).length := by
  obtain ⟨-, -, -, -, -, -, -, hfit⟩ := ctx_facts hc
  have hsz : (honRun s t c w cell).2.size ≤ (answerCounts s).length := by
    have := hfit (liveAnswers s c.2) (maskWZ t w cell) (maskTape cell)
    simp only [answerCounts, List.length_cons, List.length_map]
    unfold honRun
    omega
  exact couple_eq_of_size (honest_couple hc c w cell (by simp [answerCounts])) hsz

/-! ## The admitted branch -/

/-- **With no refusal seen in the run the model admits Core's coins**: `β ≠ 0`, `ρ₀, ρ₁` independent and the rank check
at every repetition (`ThrownZ` at `N`), and no outer coin `1` (`outer_ne_oneZ`). -/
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

/-- **At an admitted coin the source is the view's** (`tabSrcViewC` of `vZk`). -/
theorem srcZk_view (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hA : (tabZk z.table t).Admits (czZk s t z.table c)) :
    srcZk s t z c w cell = tabSrcViewC z.table t (czZk s t z.table c) (vZk s t z c w cell) := by
  unfold srcZk oZk outExe
  rw [ite_eq_left_of_eq_true _ _ (eq_true hA)]
  rfl

/-! ## The returns -/

/-- **The stopped runs return the same** (the deployed `SimFin` at our table): with no refusal seen before Core's last
round, the reading's session stopped there returns the honest session's record and proof files, or neither returns. -/
def SimFinZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ RefBeforeZ s t c.2 (answerCounts s).length →
      (cutZ s t z c w cell (answerCounts s).length).1.toOption = (runZ s t c w cell (answerCounts s).length).1.toOption

/-- **`FinZ` from the stopped runs**: both sessions are their runs stopped at Core's last round (`cutRun_eq`,
`honRun_eq_runZ`). -/
theorem finZ_of_sim {z : ZkHidden.ZkTab t} (h : SimFinZ s t z) : FinZ s t z := by
  intro hc w hw c cell hn
  rw [cutRun_eq, honRun_eq_runZ hc]
  exact h hc w hw c cell hn

/-! ## A repetition read from the source -/

/-- The honest level-0 commitment with the source's rows and salts by tree position: what the source's commitment is
(`SrcCommitZ`, `commit0Cut_leaf0`). -/
noncomputable def fill0Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (cm : FlockComplete.Commit) : FlockComplete.Commit :=
  { cm with rows := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).row0,
            salts := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).salt0 }

/-- The width of a repetition's pads tree. -/
abbrev padsNZ (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : ℕ :=
  ((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE

/-- The honest pads commitment of repetition `r` with the source's columns and salts. -/
noncomputable def fillPZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (ic : FlockComplete.InnerCommit) :
    FlockComplete.InnerCommit :=
  { ic with ch := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).ch,
            cm := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).cm,
            salts := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r).padSalt }

/-- **Repetition `r` read from the source**, answered by Core's coins to the last round, at level 0's commitment `cm`,
the extra claims and the pads commitment `ic`, from a fresh transcript. -/
noncomputable def repCZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (dom : ByteArray) (cm : FlockComplete.Commit)
    (extras : Array _root_.Flock.Claim) (ic : FlockComplete.InnerCommit) :
    FlockComplete.PS (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) :=
  (FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length) Claims.ZKMal.Masked.hsE
    (stZ t) z.sch r dom cm extras ic ((srcZk s t z c w cell 0).rep r) (priorZ s t c.2 r)
    (FlockComplete.MaskRank.masksOf #[t])[0]!).run (_root_.Flock.Transcript.init #[] dom)

/-- **The honest repetition `r`**, answered by Core's coins to the last round, at level 0's commitment `cm`, the extra
claims and the pads commitment `ic`, from a fresh transcript. -/
noncomputable def repHZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) (dom : ByteArray) (cm : FlockComplete.Commit)
    (extras : Array _root_.Flock.Claim) (ic : FlockComplete.InnerCommit) :
    FlockComplete.PS (_root_.Flock.Zk.ZkProof × _root_.Flock.Transcript) :=
  (FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) (answerCounts s).length) Claims.ZKMal.Masked.hsE
    (stZ t) z.sch z.tPad r dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm extras
    (padsZ t z cell r) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r)
    ((maskTape cell).nonce 0 r) (priorZ s t c.2 r) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
    (_root_.Flock.Transcript.init #[] dom)

/-- **The context a repetition runs in**: the headline's setting, a witness satisfying `t`, no refusal seen in the run,
`r < 2`, the honest level-0 commitment `cm0` and repetition `r`'s pads commitment `ic`, the statement's extra claims at
the link points, and a history at the repetition's first round. -/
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

/-- **The repetition read from the source runs as the honest one up to `eraseZ`** (the hybrids, the deployed
`repCut_erased` at our table): `repZ_nf`'s argument before it forgets the proofs. -/
def RepErasedZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    eraseRunZ ((repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l) =
      eraseRunZ ((repHZ s t z c w cell r dom cm0 extras ic).go l)

/-- **A repetition read from the source is the honest one** (the deployed `RepFin` at our table). -/
def RepEqZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    (repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l =
      (repHZ s t z c w cell r dom cm0 extras ic).go l

/-- **The reading's session is the honest session where its repetitions are** (the deployed `simFin_of` at our table):
the schedules, level 0's commitments (the honest ones with the source's rows and salts, `SrcCommitZ`), the link, and
repetition by repetition (`RepEqZ`), each from its first round with repetition `0`'s claim points ahead of repetition
`1`; then the same record. -/
def WalkZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  SrcCommitZ s t z → RepEqZ s t z → SimFinZ s t z

/-! ## The walk -/

/-- **Level 0's commitment from the source** is the honest one with the source's rows and salts: `commit0Cut` reads the
source's leaves for the tree and its rows and salts for the rest (`commit0Cut_leaf0`), and the tree is the honest one's
(`SrcCommitZ`, erased; `eraseC` forgets only the rows and salts). -/
theorem commit0Cut_fillZ {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle (z.sch.levels.getD 0 default)
        (srcZk s t z c w cell 0) =
      fill0Z s t z c w cell <$> FlockComplete.commitPZk Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0)
        ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 0 0) := by
  have e := FlockComplete.ext_go fun l => (hC hc w hw c cell l).1
  rw [FlockComplete.commit0Cut_leaf0 Claims.ZKMal.Masked.hsE _ _ (src := srcZk s t z c w cell 0) rfl]
  have hf : (fun cm : FlockComplete.Commit => { cm with
      rows := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).row0
      salts := (Array.range (2 ^ (z.sch.levels.getD 0 default).d)).map (srcZk s t z c w cell 0).salt0 }) =
      fill0Z s t z c w cell ∘ FlockComplete.eraseC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

/-- **Repetition `r`'s pads commitment from the source** is the honest one with the source's columns and salts
(`padsTreeCut_leaf`, `SrcCommitZ`). -/
theorem padsTreeCut_fillZ {z : ZkHidden.ZkTab t} (hC : SrcCommitZ s t z) (hc : CtxZ s t) {w : Claims.Flock.Wit}
    (hw : Traced t w) (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (r : Fin 2) :
    FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE (padsNZ t z) ((srcZk s t z c w cell 0).rep r.val) =
      fillPZ s t z c w cell r.val <$> FlockComplete.innerCommitP Claims.ZKMal.Masked.hsE (padsZ t z cell r.val)
        ((maskTape cell).innerSalt 0 r.val) := by
  have e := FlockComplete.ext_go fun l => (hC hc w hw c cell l).2 r
  rw [FlockComplete.padsTreeCut_leaf Claims.ZKMal.Masked.hsE _ (src := (srcZk s t z c w cell 0).rep r.val) rfl]
  have hf : (fun ic : FlockComplete.InnerCommit => { ic with
      ch := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).ch
      cm := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).cm
      salts := (Array.range (padsNZ t z)).map ((srcZk s t z c w cell 0).rep r.val).padSalt }) =
      fillPZ s t z c w cell r.val ∘ FlockComplete.eraseIC := rfl
  rw [hf, comp_map, e, ← comp_map]
  rfl

/-- A run's erasure is the erased program's run. -/
theorem eraseRunZ_run (prog : _root_.Flock.TMW FlockComplete.PS _root_.Flock.Zk.ZkProof) (tr : _root_.Flock.Transcript)
    (l : Array Hash.Msg) : eraseRunZ ((prog.run tr).go l) = ((FlockComplete.eraseZ <$> prog).run tr).go l := by
  rw [StateT.run_map, Claims.ZKMal.Masked.go_map]
  unfold eraseRunZ
  rcases (prog.run tr).go l with ⟨r, l'⟩
  cases r <;> rfl

/-- **The source's commitments erase to the honest ones** (`SrcCommitZ` at `commit0Cut_fillZ`, `padsTreeCut_fillZ`). -/
theorem erase_fillZ {z : ZkHidden.ZkTab t} {w : Claims.Flock.Wit} {c : Message × Live s}
    {cell : Claims.ZKMal.Masked.ExeCell} {r : ℕ} {cm0 : FlockComplete.Commit} {extras : Array _root_.Flock.Claim}
    {ic : FlockComplete.InnerCommit} {l : Array Hash.Msg} (hC : RepCtxZ s t z w c cell r cm0 extras ic l) :
    FlockComplete.eraseC (fill0Z s t z c w cell cm0) = FlockComplete.eraseC cm0 ∧
      FlockComplete.eraseIC (fillPZ s t z c w cell r ic) = FlockComplete.eraseIC ic := by
  obtain ⟨hc, hw, -, hr, hcm, hic, -⟩ := hC
  have h1 := (srcCommitZ z hc w hw c cell #[]).1
  rw [commit0Cut_fillZ (srcCommitZ z) hc hw c cell, Functor.map_map, Claims.ZKMal.Masked.go_map,
    Claims.ZKMal.Masked.go_map, Claims.ZKMal.Masked.commitPZk_quiet _ _ _ _ _ _ _ #[], hcm] at h1
  have h2 := (srcCommitZ z hc w hw c cell #[]).2 ⟨r, hr⟩
  rw [padsTreeCut_fillZ (srcCommitZ z) hc hw c cell ⟨r, hr⟩, Functor.map_map, Claims.ZKMal.Masked.go_map,
    Claims.ZKMal.Masked.go_map, FlockComplete.innerCommitP_quiet _ _ _ #[], hic] at h2
  simp only [Except.map, Prod.mk.injEq, Except.ok.injEq] at h1 h2
  exact ⟨h1.1, h2.1⟩

/-- **`RepErasedZ`** at Ligerito's source values (`SrcLigZ`): `repZ_erased` at the source's commitments, which erase to
the honest ones (`erase_fillZ`), the PIOP's and the inner proof's sources proved (`srcPiopZ`, `srcInnerZ`). -/
theorem repErasedZ_of {z : ZkHidden.ZkTab t} (hL : SrcLigZ s t z) : RepErasedZ s t z := by
  intro w c cell r dom cm0 extras ic l hC
  obtain ⟨hcm, hic⟩ := erase_fillZ hC
  obtain ⟨hc, hw, hn, hr, -, -, hex, hl⟩ := hC
  unfold repCZ repHZ
  rw [eraseRunZ_run, eraseRunZ_run]
  exact repZ_erased (srcPiopZ z) hL (srcInnerZ z) hc hw c cell hn ⟨r, hr⟩ dom hcm hic hex l hl

/-! ## What `eraseZ` forgets -/

/-- **A repetition's final-only data agree** where both runs return at one transcript and history with proofs equal up
to `eraseZ`, given the agreement `P` of two proofs. -/
def RepAgreeZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t)
    (P : _root_.Flock.Zk.ZkProof → _root_.Flock.Zk.ZkProof → Prop) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    ∀ p q tr l', (repCZ s t z c w cell r dom (fill0Z s t z c w cell cm0) extras (fillPZ s t z c w cell r ic)).go l =
        (.ok (p, tr), l') →
      (repHZ s t z c w cell r dom cm0 extras ic).go l = (.ok (q, tr), l') →
      FlockComplete.eraseZ p = FlockComplete.eraseZ q → P p q

/-- **The final-only data read from the source is the honest repetition's** (the deployed `RepFinal`). -/
abbrev RepFinalZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z Claims.ZKMal.Masked.FinalEq

/-- **Level 0's queried positions are opened in the model** (the deployed `q0At_opened` at our table): each repetition's
level-0 query positions at Core's coins (`q0Zk`, Ligerito's round `k₀ + 8`, which `czZk`'s `q0s` reads) are below `2^d`
and are the tree positions of opened positions of the model's table at `czZk` (`s0`: `padPos` lists the at most
`t_pad = 2·q` queried positions first). Where it failed, `at0C` would give the source `#[]` at a queried position. -/
def OpenedL0Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ (c : Message × Live s) (r : Fin 2) (p : ℕ), p ∈ q0Zk s t c.2 r.val →
    p < 2 ^ (z.sch.levels.getD 0 default).d ∧
      ∃ a : Fin (tabZk z.table t).z.nS, (((tabZk z.table t).T (czZk s t z.table c)).s0 (.inl a)).val = p

/-- **The pads' queried positions are opened in the model** (the step of the deployed `repOpenRest_pads` through
`padPos_of_mem` and `coinedOf_sP_val`, at our table): each of repetition `r`'s `Q` pads queries at Core's coins (the
inner proof's last round, `ligOff` at `innerOff 3`, which `czZk`'s `qP` reads), mod the pads tree's width, is the tree
position of an opened pads position of the model's table at `czZk` (`sP r`). Where it failed, `atPC` would give the
source `0` and the empty salt at a queried position. -/
def OpenedPadsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ (c : Message × Live s) (r : Fin 2) (e : ℕ), e < _root_.Flock.Zk.Q →
    ∃ a : Fin (tabZk z.table t).z.nQ, ((((tabZk z.table t).T (czZk s t z.table c)).sP r) (.inl a)).val =
      (liveCoin s c.2 (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.innerOff 3)) e).lo.toNat % padsNZ t z

/-- **Level 0's opened rows and salts** (the deployed `repOpenRest_l0`, `Claims/ZK/FinExe.lean`, at our table): in a
repetition's context, where the repetition read from the source and the honest one both return at one transcript and
history, their level-0 openings' rows and salts agree. Both open level 0 at `q0Zk`'s positions (the x-free
`FinRep.repCut_open0`, `FinRep.repPZk_open0`, after `piopZk` rounds from `repAt`); there `fill0Z`'s row and salt are the
view's (`srcZk_view`, `at0C` at an opened position: `OpenedL0Z`), which are the honest commitment's (`commitRowsP_rows`,
`FinRep.commitRowsP_salts`): the row by `readMaskZ`/`lanes_readZ` (the deployed `row0_exe`), the salt by
`salt0_readZ`. -/
abbrev RepL0Z (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z fun p q => p.proof.ligerito.initialProof.rows = q.proof.ligerito.initialProof.rows ∧
    p.proof.ligerito.initialProof.salts = q.proof.ligerito.initialProof.salts

/-- **The pads' opened columns and salts** (the deployed `repOpenRest_pads`, `Claims/ZK/FinPads.lean`, at our table):
in a repetition's context, where the repetition read from the source and the honest one both return at one transcript
and history, their inner proofs' opened columns and salts agree. Both open their pads commitment at `padQs` of their
last round (the x-free `repCut_padsAt`, `repPZk_padsAt`; the round from `repPZk_exact`); there `fillPZ`'s columns and
salt are the view's (`srcZk_view`, `atPC` at an opened position: `OpenedPadsZ`), which are the honest pads' codes and
salt (`innerCommitP_rows`, `innerCommitP_salts`): by `colPAtZ`/`padExeZ` and `readPadsZ` (the deployed `srcV_pads`,
`colPAt_exe`). -/
abbrev RepPadsZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  RepAgreeZ s t z fun p q => p.inner.opened = q.inner.opened ∧ p.inner.salts = q.inner.salts

/-- **The honest repetition's `τ` is the view's** (the deployed `RepTau` at our table). -/
def RepTauZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  ∀ w c cell r dom cm0 extras ic l, RepCtxZ s t z w c cell r cm0 extras ic l →
    ∀ q tr l', (repHZ s t z c w cell r dom cm0 extras ic).go l = (.ok (q, tr), l') →
      q.inner.tau = ((srcZk s t z c w cell 0).rep r).tau

/-- **The source's `τ` salt is the honest pads'** at an admitted coin: the view's `y_τ` reads the cell's field, which
`padsOf` fits to `TAU_SALT_BYTES` (the deployed `srcV_tauSalt`). -/
theorem tauSaltZ (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) {r : ℕ} (hr : r < 2) :
    ((srcZk s t z c w cell 0).rep r).tauSalt = (padsZ t z cell r).tauSalt := by
  rw [srcZk_view z c w cell (admitsZ_of hc z c hn)]
  simp only [tabSrcViewC, ↓reduceIte, hr, ↓reduceDIte]
  show ZkView.saltBytes (cell.2.1.2.2 ⟨r, hr⟩) = FlockComplete.fitBytes 192 (Claims.ZKMal.Masked.fAt ByteArray.empty
    (fun r => ZkView.saltBytes ((Claims.ZKMal.Masked.cellAt (fun _ => cell) 0).2.1.2.2 r)) r)
  rw [Claims.ZKMal.Masked.cellAt_lt _ (by decide), Claims.ZKMal.Masked.fAt_lt _ _ hr,
    Claims.ZKMal.Masked.fitBytes_of_size (Claims.ZKMal.Masked.saltBytes_size _)]

/-- **The source's `τ` is the view's** at an admitted coin (the deployed `srcV_tau`). -/
theorem srcZk_tau (hc : CtxZ s t) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (hn : ¬ RefBeforeZ s t c.2 (answerCounts s).length) {r : ℕ} (hr : r < 2) :
    ((srcZk s t z c w cell 0).rep r).tau = FlockLevel3.GF128.val ((vZk s t z c w cell).tau ⟨r, hr⟩) := by
  rw [srcZk_view z c w cell (admitsZ_of hc z c hn)]
  simp only [tabSrcViewC, ↓reduceIte, hr, ↓reduceDIte]

/-- **`RepTauZ`** (the deployed `repTau_of`): the honest repetition's inner proof is `innerP` after the
shared phases (`FinTau.repPZk_map_inner`), which end at the repetition's `ζ` round (`innerPreZ_slot`); `innerP` returning
there has answered the batching coins, and its `τ` is `InZ.tau` at that round's coins (`FinTau.innerP_cut_tau`), the
view's by `SrcTauValZ`, the source's (`srcZk_tau`). -/
theorem repTauZ (z : ZkHidden.ZkTab t) : RepTauZ s t z := by
  intro w c cell r dom cm0 extras ic l hC q tr l' e
  obtain ⟨hc, hw, hn, hr, -, -, hex, hl⟩ := hC
  unfold repHZ at e
  have e1 := Claims.ZKMal.Masked.FinTau.run_map_ok (fun z => z.inner) e
  rw [Claims.ZKMal.Masked.FinTau.repPZk_map_inner] at e1
  obtain ⟨o, t₁, l₁, h₁, h₂⟩ := Claims.ZKMal.Masked.FinTau.runT_bind_ok e1
  obtain ⟨hlt, htau⟩ := Claims.ZKMal.Masked.FinTau.innerP_cut_tau h₂
  rw [htau, srcTauValZ z hc w hw c cell _ hn ⟨r, hr⟩ dom cm0 ic extras hex l hl o t₁ l₁ h₁ hlt, srcZk_tau hc z c w cell hn hr]

/-- **`RepFinalZ` from its parts**: `τ`'s salt is the source's in the repetition read from it
(`FinRep.repCut_map_tauSalt`) and the honest pads' in the honest one (`FinRep.repPZk_map_tauSalt`), equal by `tauSaltZ`;
`τ` is the source's (`FinRep.repCut_map_tau`) and the honest one's (`RepTauZ`); the rest is `RepL0Z` and `RepPadsZ`. -/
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

/-- **`RepEqZ` from the hybrids and the final-only data**: a run is fixed by its erasure and its final-only data
(`eq_of_go_eraseZ`). -/
theorem repEqZ_of {z : ZkHidden.ZkTab t} (hN : RepErasedZ s t z) (hF : RepFinalZ s t z) : RepEqZ s t z :=
  fun w c cell r dom cm0 extras ic l hC => Claims.ZKMal.Masked.eq_of_go_eraseZ (hN w c cell r dom cm0 extras ic l hC)
    fun p q tr l' hp hq hz => hF w c cell r dom cm0 extras ic l hC p q tr l' hp hq hz

/-- **`FinZ` from its parts**: the walk (`WalkZ`) at the commitments (`srcCommitZ`), the hybrids up to `eraseZ`
(`repErasedZ_of`, at Ligerito's source values `SrcLigZ`), `τ` (`repTauZ`) and its salt, and the opened positions' data
(`RepL0Z`, `RepPadsZ`). -/
theorem finZ_of {z : ZkHidden.ZkTab t} (hW : WalkZ s t z) (hLig : SrcLigZ s t z) (hL : RepL0Z s t z)
    (hP : RepPadsZ s t z) : FinZ s t z :=
  finZ_of_sim (hW (srcCommitZ z) (repEqZ_of (repErasedZ_of hLig) (repFinalZ_of (repTauZ z) hL hP)))

end FlockArgument.Masked
