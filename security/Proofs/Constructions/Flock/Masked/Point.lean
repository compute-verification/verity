import Proofs.Constructions.Flock.Masked.Law
import Proofs.Flock.Claims.ZK.SimLig
import Proofs.Flock.Claims.ZK.SimInner

/-!
# The two sessions compared, and what refuses them

Definitions of the honest and the reading's sessions stopped after a round (`runZ`, `cutZ`), of their repetitions and
commitments, and of the coins that show a refusal (`RefBeforeZ`).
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
    FlockTags s.profile.files.tags ∧ s.profile.files.count ≤ 1 ∧
    Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)

/-- A context's tags are of the circuit profile's class. -/
theorem CtxZ.tags (hc : CtxZ s t) : FlockTags (Verity.Flock.Masked.tags s.profile.files) :=
  let ⟨_, _, _, hT, _⟩ := hc
  masked_tags hT

/-- A context's session is its statement's. -/
theorem CtxZ.spec_eq (hc : CtxZ s t) : s.spec = t.spec :=
  let ⟨_, _, _, hT, hcnt, hs⟩ := hc
  (masked_setupHidden hT hcnt hs).2.1

/-- A context's statement is `Stmt.setupHidden`'s. -/
theorem CtxZ.hidden (hc : CtxZ s t) : _root_.Flock.Stmt.setupHidden (Verity.Flock.Masked.tags s.profile.files)
    s.profile.files.circuitFile s.profile.files.publicFile
    (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table])) s.profile.files.tables
    (some (_root_.Flock.norm s.sample)) s.profile.files.partition s.profile.files.program = .ok t := by
  obtain ⟨_, _, _, hT, hcnt, hs⟩ := hc
  have h := (masked_setupHidden hT hcnt hs).1
  rwa [zkCoins_toExec hcnt] at h

/-- A context's statement and regions are well formed. -/
theorem CtxZ.wf (hc : CtxZ s t) : StmtWF t ∧ RegionsWF t := HiddenExec.setupHidden_wf hc.hidden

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

/-- The honest level-0 commitment on the cell's tape. -/
noncomputable abbrev commitHZ {M : Type → Type} [Monad M] (hs : _root_.Flock.Hashes M) (z : ZkHidden.ZkTab t)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : M FlockComplete.Commit :=
  FlockComplete.commitPZk hs (stZ t).merkle (z.sch.levels.getD 0 default) z.tPad
    (FlockComplete.packed (trZ t w cell) (stZ t).m) ((maskTape cell).extra 0) ((maskTape cell).lanePad 0)
    ((maskTape cell).salt 0 0 0)

/-- The honest commitment to repetition `r`'s pads on the cell's tape. -/
noncomputable abbrev commitPadsZ {M : Type → Type} [Monad M] (hs : _root_.Flock.Hashes M) (z : ZkHidden.ZkTab t)
    (cell : Claims.ZKMal.Masked.ExeCell) (r : ℕ) : M FlockComplete.InnerCommit :=
  FlockComplete.innerCommitP hs (padsZ t z cell r) ((maskTape cell).innerSalt 0 r)

section Repetition

variable (s) (z : ZkHidden.ZkTab t) (c : Message × Live s) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell)
  (n r : ℕ) (dom : ByteArray) (cm : FlockComplete.Commit) (extras : Array _root_.Flock.Claim)
  (ic : FlockComplete.InnerCommit)

/-- Repetition `r` read from the source, stopped after round `n`'s send, at the given commitments and extra claims. -/
noncomputable def repCZ : _root_.Flock.TMW FlockComplete.PS _root_.Flock.Zk.ZkProof :=
  FlockComplete.repCut (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE (stZ t) z.sch r dom cm extras
    ic ((srcZk s t z c w cell 0).rep r) (priorZ s t c.2 r) (FlockComplete.MaskRank.masksOf #[t])[0]!

/-- The honest repetition `r`, stopped after round `n`'s send, at the given commitments and extra claims. -/
noncomputable def repHZ : _root_.Flock.TMW FlockComplete.PS _root_.Flock.Zk.ZkProof :=
  FlockComplete.repPZk (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE (stZ t) z.sch z.tPad r dom
    (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm extras (padsZ t z cell r) ic
    ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r) ((maskTape cell).nonce 0 r)
    (priorZ s t c.2 r) (FlockComplete.MaskRank.masksOf #[t])[0]!

/-- The honest repetition `r` up to its inner proof, from a fresh transcript. -/
noncomputable def innerPreZ := (FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n)
    Claims.ZKMal.Masked.hsE (stZ t) z.sch z.tPad r dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm
    extras (padsZ t z cell r) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r)
    ((maskTape cell).nonce 0 r) (priorZ s t c.2 r) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
  (_root_.Flock.Transcript.init #[] dom)

end Repetition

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

/-- A fitted masked setting's repetition plan has at least two rounds. -/
theorem plan_two_of_fitted {p : Plain.Profile} {sample : Lean.Json}
    (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) : 2 ≤ s.schedule.plan.length := by
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨sch, tPad, -, -, -, hplan⟩ := plan_of_setting hset hs
  rw [hplan]
  simp [planZk, replayCoins_toList]

/-- Where some witness satisfies `t`, the masked table of a hidden-output `--zk` sample of `t` is a `ZkTab`'s. -/
theorem zkTab_of_sample {I : FlockSoundness.Discharge.Exec.Inputs} {n mPts : ℕ} {S : Finset (Fin n)}
    {d : Lean.Json} (y : ZkHidden.SampleSetupZKH I mPts S d) (hy : y.x.st = t)
    (hzk : _root_.Flock.Zk.shapeOk t = .ok ()) (hmask : Composed.MaskSetup t) (hwhole : Composed.WholeWords t)
    {w : Claims.Flock.Wit} (hw : Traced t w) : ∃ z : ZkHidden.ZkTab t, t.mPts = mPts ∧ HEq z.table y.table := by
  obtain ⟨hwf, hsat⟩ := hw
  subst hy
  refine ⟨⟨y.x.wf, hzk, hmask, hwhole, ⟨_, Composed.RegionsHold.of_satisfies hsat⟩, y.sch, y.tPad, y.hz⟩,
    y.x.hmPts, ?_⟩
  obtain ⟨⟨st, h, D, hD, hS, hg, hblk, m, k0, l₀, l₁, rest, ext, hsch, hm, hmPts, wf⟩, sch, tPad, hz, hshape, hmsch,
    hpad, hN, hL, hpos⟩ := y
  subst hmPts
  exact heq_of_eq rfl

end FlockArgument.Masked
