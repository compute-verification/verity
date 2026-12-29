import Proofs.Flock.Argument.Masked.Law
import Proofs.Flock.Claims.ZK.SimLig
import Proofs.Flock.Claims.ZK.SimInner

/-!
# The honest messages at Core's answers are the reading's, in parts

`PointFull` from four statements about the honest session and the reading's, each deterministic: they send the same
bodies before a refusal (`SessionZ`), a run's early bodies are its stopped run's (`PrefixZ`), neither goes past a seen
throw (`StopZ`), and with no refusal they return the same (`FinZ`). `lawZk_of_parts` is `LawZk` from them.
-/

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The table model's honest output at Core's coins `c`, the witness `w` and the window's cell. -/
noncomputable def oZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk z.table t).T (czZk s t z.table c)).tab.View ⊕ ((tabZk z.table t).T (czZk s t z.table c)).tab.Cut :=
  outExe (tabZk z.table t) (czZk s t z.table c) (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2

/-- What the reading's session reads from the model's output. -/
noncomputable def srcZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : ℕ → FlockComplete.TabSrc :=
  srcOf z.table t (czZk s t z.table c) (oZk s t z c w cell)

/-- The reading's session: the masked session on the source of the model's honest output. -/
noncomputable def cutRun (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : Session :=
  sessZk s t c.2 (srcZk s t z c w cell)

/-- The witness with its mask slot set to the mask words the honest prover draws from its tape. -/
noncomputable def maskWZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Claims.Flock.Wit :=
  FlockComplete.ZkTables.maskW #[t] w (maskTape cell).mask

/-- The honest prover's session at Core's answers, on the witness with its mask slot the cell's. -/
noncomputable def honRun (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : Session :=
  FlockComplete.sessionSZk sha512 (liveAnswers s c.2) s.spec #[t] (maskWZ t w cell) (maskTape cell)

/-- The reading's session stopped right after round `n`'s send. -/
noncomputable def cutZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) : Session :=
  (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (srcZk s t z c w cell)).go #[]

/-- The honest session answered by Core's coins and stopped right after round `n`'s send. -/
noncomputable def runZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) : Session :=
  (FlockComplete.sessionPZk (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))
    (maskTape cell)).go #[]

/-- Body `i` is read before every seen outer coin `1`: no repetition whose second round's answer holds an outer coin `1`
has its third round at or before `i`. -/
def BodyOk (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (i : ℕ) : Prop :=
  ∀ q < 2, repAt s q + 2 ≤ i → ¬ OuterIn s t A q

/-- Repetition `q`'s claim points at Core's coins. -/
def ptsZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (q : ℕ) : Array (List _root_.Flock.F128) :=
  FlockComplete.MaskRank.claimPoints t.m t.c.kLog fun j e => liveCoin s ω (repAt s q + j) e

/-- The round of repetition `q`'s rank check, after its zerocheck's and lincheck's `m + k_log − 6` rounds. -/
def rankSlotZ (s : Setting) (t : _root_.Flock.Stmt) (q : ℕ) : ℕ := repAt s q + (t.m + t.c.kLog - 6)

/-- Core's coins before round `n` show a throw: at some repetition, a refusing rank check with both checks' rounds
reached, a dependent pair `ρ₀, ρ₁`, or a zero `β`. -/
def ThrownZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (n : ℕ) : Prop :=
  ∃ q < 2,
    (rankSlotZ s t 0 ≤ n ∧ rankSlotZ s t q ≤ n ∧
      FlockComplete.MaskRank.maskRankOk ((if q = 1 then ptsZ s t ω 0 else #[]) ++ ptsZ s t ω q)
        (Composed.maskWordsOf t) = false) ∨
    (∃ a, rhoOff s t = some a ∧ repAt s q + a + 1 < n ∧
      _root_.Flock.Zk.rhoIndependent (coreK s ω (repAt s q + a), coreK s ω (repAt s q + a + 1)) = false) ∨
    (∃ b, betaOff s t = some b ∧ repAt s q + b < n ∧ (liveCoin s ω (repAt s q + b) 0).isZero = true)

/-- Core's coins before round `n` show a refusal: an answered outer coin `1`, or a throw. -/
def RefBeforeZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (n : ℕ) : Prop :=
  (∃ q < 2, repAt s q + 1 < n ∧ OuterIn s t (liveAnswers s ω) q) ∨ ThrownZ s t ω n

/-- A fitted masked setting at the circuit profile's tag class and one table, `t` its statement. -/
def CtxZ (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∃ (p : Plain.Profile) (sample : Lean.Json), Verity.Flock.Masked.fitted p sample = .ok s ∧
    PlainTags s.profile.files.tags ∧ s.profile.files.count ≤ 1 ∧
    Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)

/-- If some witness satisfies `t`, the masked table `Tz` is a `ZkTab`'s. -/
def TableIdZ (t : _root_.Flock.Stmt) {mPts : ℕ} (Tz : TabZK 𝔽 mPts) : Prop :=
  (∃ w, Traced t w) → ∃ z : ZkHidden.ZkTab t, t.mPts = mPts ∧ HEq z.table Tz

/-- The two sessions, stopped after round `n`, send the same bodies, where Core's coins before `n` show no refusal. -/
def SessionZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → (cutZ s t z c w cell n).2 = (runZ s t c w cell n).2

/-- Body `i ≤ n` of a session is that of its run stopped after round `n`'s send: of the reading's for `n` at most Core's
rounds, of the honest one at every `n`, and there at every body once `n` reaches Core's rounds. -/
def PrefixZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n i : ℕ),
    (i ≤ n → n ≤ (answerCounts s).length → (cutRun s t z c w cell).2[i]? = (cutZ s t z c w cell n).2[i]?) ∧
      (i ≤ n ∨ (answerCounts s).length ≤ n → (honRun s t c w cell).2[i]? = (runZ s t c w cell n).2[i]?)

/-- Where Core's coins before round `i` show a throw, neither session sends body `i`, and neither returns. -/
def StopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    ThrownZ s t c.2 i →
      (cutRun s t z c w cell).2[i]? = none ∧ (honRun s t c w cell).2[i]? = none ∧
        (cutRun s t z c w cell).1.toOption = none ∧ (honRun s t c w cell).1.toOption = none

/-- Where Core's coins show no refusal, the reading's session returns the honest session's record and proof files. -/
def FinZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ RefBeforeZ s t c.2 (answerCounts s).length →
      (cutRun s t z c w cell).1.toOption = (honRun s t c w cell).1.toOption

/-- The bodies before a seen outer coin `1` are the same. -/
def BodiesZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    BodyOk s t (liveAnswers s c.2) i → (cutRun s t z c w cell).2[i]? = (honRun s t c w cell).2[i]?

/-- With no outer coin `1` the two sessions return the same proof files, or neither returns. -/
def FinalZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ OuterOneZk s t c.2 → (cutRun s t z c w cell).1.toOption = (honRun s t c w cell).1.toOption

/-- The one table's setup. -/
abbrev stZ (t : _root_.Flock.Stmt) : _root_.Flock.Setup := (FlockDeploy.tabsOf #[t])[0]!

/-- The one table's pad layout at the `ZkTab`'s schedule. -/
abbrev layZ (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : _root_.Flock.Zk.PadLayout :=
  _root_.Flock.Zk.PadLayout.new (stZ t).m (stZ t).kLog z.sch.k0

/-- Repetition `r`'s pads on the cell's tape. -/
noncomputable abbrev padsZ (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (cell : Claims.ZKMal.Masked.ExeCell)
    (r : ℕ) : FlockComplete.PadsZk :=
  FlockComplete.padsOf (maskTape cell) 0 r (layZ t z)

/-- The one table's trace of the witness masked from the cell. -/
noncomputable abbrev trZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    FlockComplete.Trace :=
  (FlockComplete.tracesOf #[t] (maskWZ t w cell))[0]!

/-- The link's points at Core's coins. -/
def ptsLZ (s : Setting) (ω : Live s) : Array (Array _root_.Flock.F128) :=
  (Array.range s.spec.points).map fun p => (Array.range s.spec.mPts).map fun i => liveCoin s ω 0 (p * s.spec.mPts + i)

/-- Repetition `r`'s earlier claim points at Core's coins: repetition `0`'s at `r = 1`. -/
def priorZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (r : ℕ) : Array (List _root_.Flock.F128) :=
  if r = 1 then ptsZ s t ω 0 else #[]

/-- The commitments built from the source's leaves agree with the honest prover's but for their rows, columns and salts,
which the bodies do not read. -/
def SrcCommitZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (l : Array Hash.Msg),
    (FlockComplete.eraseC <$> FlockComplete.commit0Cut Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) (srcZk s t z c w cell 0)).go l =
      (FlockComplete.eraseC <$> FlockComplete.commitPZk Claims.ZKMal.Masked.hsE (stZ t).merkle
        (z.sch.levels.getD 0 default) z.tPad (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0)
        ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 0 0)).go l ∧
    ∀ r : Fin 2,
      (FlockComplete.eraseIC <$> FlockComplete.padsTreeCut Claims.ZKMal.Masked.hsE
          (((layZ t z).len + _root_.Flock.Zk.K_PAD).nextPowerOfTwo * 2 ^ _root_.Flock.Zk.INNER_LOG_INV_RATE)
          ((srcZk s t z c w cell 0).rep r.val)).go l =
        (FlockComplete.eraseIC <$> FlockComplete.innerCommitP Claims.ZKMal.Masked.hsE (padsZ t z cell r.val)
          ((maskTape cell).innerSalt 0 r.val)).go l

/-- Before a round with no refusal seen, the source holds the honest PIOP's values at Core's coins from repetition `r`'s
first round on. -/
def SrcPiopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
      14 ≤ (stZ t).m ∧
      FlockComplete.PiopSrc (liveCoin s c.2) n (stZ t) (layZ t z) (padsZ t z cell r.val).h (trZ t w cell)
        ((srcZk s t z c w cell 0).rep r.val) extras (repAt s r.val)

/-- Before a round with no refusal seen, wherever repetition `r`'s honest PIOP returns, the source holds what the honest
level-0 opening computes at Core's coins. -/
def SrcLigZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
      (ic : FlockComplete.InnerCommit) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
    ∀ l : Array Hash.Msg, l.size = repAt s r.val →
    ∀ zp lp ss T sws t' l',
      ((FlockComplete.piopPZk (FlockComplete.asksCut (liveCoin s c.2) n) (stZ t) (layZ t z) (padsZ t z cell r.val).h
          (trZ t w cell) (FlockComplete.flat cm0.cap) ic.root extras (priorZ s t c.2 r.val)
          (FlockComplete.MaskRank.masksOf #[t])[0]!).run (_root_.Flock.Transcript.init #[] dom)).go l =
        (.ok ((zp, lp, ss, T, sws), t'), l') →
      FlockComplete.LigLock.LigHyp (liveCoin s c.2) n l'.size (stZ t).merkle z.sch
        (FlockComplete.packed (trZ t w cell) (stZ t).m) (FlockComplete.basisVals sws ((stZ t).m - 7)) (layZ t z)
        (padsZ t z cell r.val).h r.val z.tPad ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
        ((maskTape cell).salt 0 r.val) ((srcZk s t z c w cell 0).rep r.val)

/-- The honest shared phases of repetition `r` at Core's coins, begun at the log `l`, reach the inner proof: they return
`o` at the transcript `t'`, leaving `l'`. -/
def ReachesInnerZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
    (ic : FlockComplete.InnerCommit) (extras : Array _root_.Flock.Claim) (l : Array Hash.Msg)
    (o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin))
    (t' : _root_.Flock.Transcript) (l' : Array Hash.Msg) : Prop :=
  ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
    (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
    (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
    ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
    (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l')

/-- Before a round with no refusal seen, wherever a run reaches repetition `r`'s inner proof, the source holds the
honest inner proof's values, each where its round is answered. -/
def SrcInnerZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
      (ic : FlockComplete.InnerCommit) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
    ∀ l : Array Hash.Msg, l.size = repAt s r.val →
    ∀ o t' l', ReachesInnerZ s t z c w cell n r dom cm0 ic extras l o t' l' →
      FlockComplete.SimInner.InnerSrc (liveCoin s c.2) n _root_.Flock.Sha512.hash (layZ t z) (padsZ t z cell r.val)
        o.2.2.2 ((srcZk s t z c w cell 0).rep r.val) l'.size

/-- A throw seen before round `n` is seen before every later round. -/
theorem thrownZ_mono {ω : Live s} {n n' : ℕ} (h : n ≤ n') (hT : ThrownZ s t ω n) : ThrownZ s t ω n' := by
  obtain ⟨q, hq, h1 | h1 | h1⟩ := hT
  · exact ⟨q, hq, .inl ⟨by omega, by omega, h1.2.2⟩⟩
  · obtain ⟨a, ha, h2, h3⟩ := h1
    exact ⟨q, hq, .inr (.inl ⟨a, ha, by omega, h3⟩)⟩
  · obtain ⟨b, hb, h2, h3⟩ := h1
    exact ⟨q, hq, .inr (.inr ⟨b, hb, by omega, h3⟩)⟩

/-- A refusal seen before round `n` is seen before every later round. -/
theorem refBeforeZ_mono {ω : Live s} {n n' : ℕ} (h : n ≤ n') (hR : RefBeforeZ s t ω n) : RefBeforeZ s t ω n' := by
  rcases hR with ⟨q, hq, hpos, hO⟩ | hT
  · exact .inl ⟨q, hq, by omega, hO⟩
  · exact .inr (thrownZ_mono h hT)

/-- The reading's session is its run stopped at Core's last round. -/
theorem cutRun_eq (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : cutRun s t z c w cell = cutZ s t z c w cell (answerCounts s).length := rfl

/-- The bodies before a seen outer coin `1` are the same, from the stopped runs. -/
theorem bodiesZ_of {z : ZkHidden.ZkTab t} (hS : SessionZ s t z) (hP : PrefixZ s t z) (hT : StopZ s t z) :
    BodiesZ s t z := by
  intro hc w hw c cell i hi
  by_cases hR : RefBeforeZ s t c.2 i
  · rcases hR with ⟨q, hq, hpos, hO⟩ | hR
    · exact absurd hO (hi q hq (by omega))
    · obtain ⟨h1, h2, -, -⟩ := hT hc w hw c cell i hR
      rw [h1, h2]
  · by_cases hiN : i ≤ (answerCounts s).length
    · rw [(hP hc w hw c cell i i).1 le_rfl hiN, (hP hc w hw c cell i i).2 (.inl le_rfl), hS hc w hw c cell i hR]
    · have hR' : ¬ RefBeforeZ s t c.2 (answerCounts s).length := fun h => hR (refBeforeZ_mono (by omega) h)
      rw [(hP hc w hw c cell _ i).2 (.inr le_rfl), cutRun_eq, hS hc w hw c cell _ hR']

/-- With no outer coin `1` the two sessions return the same, from the runs' ends. -/
theorem finalZ_of {z : ZkHidden.ZkTab t} (hF : FinZ s t z) (hT : StopZ s t z) : FinalZ s t z := by
  intro hc w hw c cell hO
  by_cases hR : RefBeforeZ s t c.2 (answerCounts s).length
  · rcases hR with ⟨q, hq, -, hI⟩ | hR
    · exact absurd ((outerOneZk_iff s t c.2).2 ⟨q, hq, hI⟩) hO
    · obtain ⟨-, -, h1, h2⟩ := hT hc w hw c cell _ hR
      rw [h1, h2]
  · exact hF hc w hw c cell hR

/-- The honest reply's layout of two runs is the same at a reply position not cut by `StopsAt`, where their bodies agree
before every seen outer coin `1` and their results agree where there is none. -/
theorem msgsOfRun_parts (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hL : 2 ≤ s.schedule.plan.length) {ω : Live s} {R S : Session} (nonce : ByteArray)
    (hB : ∀ i, BodyOk s t (liveAnswers s ω) i → R.2[i]? = S.2[i]?)
    (hF : ¬ OuterOneZk s t ω → R.1.toOption = S.1.toOption) {k : ℕ} (hk : s.schedule.turns[k]? = some .reply)
    (hs : ¬ StopsAt s t (liveAnswers s ω) k) : msgsOfRun s nonce R k = msgsOfRun s nonce S k := by
  have hN := rounds_length (s := s)
  have hfin : 5 + 2 * (rounds s).length ≤ k → ¬ OuterOneZk s t ω := by
    intro hk5 hO
    obtain ⟨q, hq, hI⟩ := (outerOneZk_iff s t ω).1 hO
    refine hs ⟨q, hq, ?_, hI⟩
    simp only [outerPos, repAt]
    have : q * s.schedule.plan.length ≤ s.schedule.plan.length := by
      interval_cases q <;> simp
    omega
  unfold msgsOfRun
  rcases reply_position hp hw hk with rfl | rfl | rfl | ⟨j, hj, rfl⟩ | rfl | rfl
  · simp only [↓reduceIte]
  · simp only [show ¬ ((2 : ℕ) = 0) by decide, ↓reduceIte]
    rw [hB 0 fun q _ h => absurd h (by simp only [repAt]; omega)]
  · simp only [show ¬ ((4 : ℕ) = 0) by decide, show ¬ ((4 : ℕ) = 2) by decide, ↓reduceIte]
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    rw [hB (1 + (5 + 2 * j - 5) / 2) fun q hq h hI => hs ⟨q, hq, by simp only [outerPos]; omega, hI⟩]
  all_goals
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    have e := hF (hfin (by omega))
    rcases R with ⟨r1, r2⟩
    rcases S with ⟨s1, s2⟩
    dsimp only at e ⊢
    cases r1 <;> cases s1 <;> simp only [Except.toOption, reduceCtorEq, Option.some.injEq] at e ⊢
    subst e
    rfl

/-- `PointFull` at a `ZkTab`'s table, where the two sessions' bodies and results agree. -/
theorem pointFull_of_parts (hc : CtxZ s t) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hL : 2 ≤ s.schedule.plan.length) (z : ZkHidden.ZkTab t) (hB : BodiesZ s t z) (hF : FinalZ s t z) :
    PointFull s t z.table := by
  refine ⟨cellRandZk z, fibersEq_cellRandZk z, fun w hwt c x k hk => ?_⟩
  unfold honestMsgA readMsgs msgsZkR msgsZk
  by_cases hs : StopsAt s t (liveAnswers s c.2) k
  · rw [ite_eq_left hs, ite_eq_left hs]
  rw [ite_eq_right hs, ite_eq_right hs]
  exact (msgsOfRun_parts hp hw hL _ (fun i hi => (hB hc w hwt c x.2 i hi).symm)
    (fun hO => (hF hc w hwt c x.2 hO).symm) hk hs)

/-- `PointFull` from the four parts, at any table a `ZkTab`'s is, where a witness satisfies `t`. -/
theorem pointFull_of_tableId (hc : CtxZ s t) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hL : 2 ≤ s.schedule.plan.length) {mPts : ℕ} {Tz : TabZK 𝔽 mPts} (hI : TableIdZ t Tz)
    (hex : ∃ w, Traced t w)
    (hparts : ∀ z : ZkHidden.ZkTab t, SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z) :
    PointFull s t Tz := by
  obtain ⟨z, hm, hz⟩ := hI hex
  subst hm
  obtain rfl := eq_of_heq hz
  obtain ⟨hS, hP, hT, hF⟩ := hparts z
  exact pointFull_of_parts hc hp hw hL z (bodiesZ_of hS hP hT) (finalZ_of hF hT)

/-- A fitted masked setting's repetition plan has at least two rounds. -/
theorem plan_two_of_fitted {p : Plain.Profile} {sample : Lean.Json}
    (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) : 2 ≤ s.schedule.plan.length := by
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨sch, tPad, -, -, -, hplan, -⟩ := plan_of_setting hset hs
  rw [hplan]
  simp [planZk, replayCoins_toList]

/-- The masked table of a hidden-output `--zk` sample of `t` is a `ZkTab`'s. -/
theorem tableIdZ_of_sample {I : FlockSoundness.Discharge.Exec.Inputs} {n mPts : ℕ} {S : Finset (Fin n)}
    {d : Lean.Json} (y : ZkHidden.SampleSetupZKH I mPts S d) (hy : y.x.st = t)
    (hzk : _root_.Flock.Zk.shapeOk t = .ok ()) (hmask : Composed.MaskSetup t) (hwhole : Composed.WholeWords t) :
    TableIdZ t y.table := by
  rintro ⟨w, hwf, hsat⟩
  subst hy
  refine ⟨⟨y.x.wf, hzk, hmask, hwhole, ⟨_, Composed.RegionsHold.of_satisfies hsat⟩, y.sch, y.tPad, y.hz⟩,
    y.x.hmPts, ?_⟩
  obtain ⟨⟨st, h, D, hD, hS, hg, hblk, m, k0, l₀, l₁, rest, ext, hsch, hm, hmPts, wf⟩, sch, tPad, hz, hshape, hmsch,
    hpad, hN, hL, hpos⟩ := y
  subst hmPts
  exact heq_of_eq rfl

/-- `LawZk` at a fitted masked setting's table, where every `ZkTab` of `t` meets the four parts. -/
theorem lawZk_of_parts {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t))
    {n : ℕ} (y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin n))
      (_root_.Flock.norm s.sample)) (hy : y.x.st = t) (hM : MaskSlot t)
    (hparts : ∀ z : ZkHidden.ZkTab t, SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z) :
    LawZk s t y.table := by
  by_cases hex : ∃ w, Traced t w
  · obtain ⟨hp, hw⟩ := points_of_fitted h hT hc hs
    obtain ⟨hst, -, hzk⟩ := masked_setupHidden hT hc hs
    have hI := tableIdZ_of_sample y hy hzk hM.1 (setupHidden_whole hst)
    exact lawZk_of_point (pointZk_of_ans hp hw (pointAns_of_full hp hw (sendsFitZk_of_fitted h hT hc hs)
      (pointFull_of_tableId ⟨p, sample, h, hT, hc, hs⟩ hp hw (plan_two_of_fitted h hs) hI hex hparts)))
  · exact fun w hw => absurd ⟨w, hw⟩ hex

end FlockArgument.Masked
