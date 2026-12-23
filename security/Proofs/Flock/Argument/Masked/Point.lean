import Proofs.Flock.Argument.Masked.Law
import Proofs.Flock.Claims.ZK.SimLig
import Proofs.Flock.Claims.ZK.SimInner

/-!
# The refinement at Core's answers, in parts

`PointFull s t Tz` (`Masked/Law.lean`) is the last open premise of masked SHVZK. This module states it as parts, each
deterministic and about the one table, Core's answers and the window's cell, and proves it from them. At a `ZkTab z`
whose table is `Tz` (`TableIdZ`), the reading of the cell is `cellRandZk z`, and two sessions are compared at Core's
coins `c` and the cell: the honest prover's pure session on the witness masked from the cell (`honRun`, at `maskWZ`)
and the reading's (`cutRun`, `sessZk` on the source of the model's honest output `oZk`). Both messages refuse at
`StopsAt` alike, so `PointFull` is: every body read before a seen outer coin `1` is the same (`BodiesZ`), and with no
outer coin `1` both return the same proof files or neither returns (`FinalZ`) (`pointFull_of_parts`,
`msgsOfRun_parts`).

Those two are from the runs stopped right after round `n`'s send (`runZ`, `cutZ`: the deployed `runExe`, `runCut` at
our table):

* `SessionZ`: at a round `n` before which Core's coins show no refusal (`RefBeforeZ`), the two stopped runs send the
  same bodies. The deployed `SimSession` at our table: the source's values (`SrcCommitZ`, `SrcPiopZ`, `SrcLigZ`,
  `SrcInnerZ`: the deployed `SimCommit`, `PiopSrcE`, `LigSrcE`, `InnerSrcE`) and their assembly (`AssembleZ`, the
  deployed `simSession_of` through the x-free hybrid cores).
* `PrefixZ`: a run's body `i ≤ n` is the run stopped after `n`'s, the reading's for `n` at most Core's rounds.
  Executable code only (the deployed `PrefixLive`). Proved: `prefixZ` (`Masked/Stops.lean`).
* `StopZ`: where Core's coins before round `i` show a throw (`ThrownZ`: a rank check, a dependent `ρ` pair, a zero
  `β`), neither run sends body `i` and neither returns (the deployed `sessionPZk_rank_stop`, `_rho_stop`, `_beta_stop`).
* `FinZ`: where no refusal is seen in the whole run, the two return the same (the deployed `SimFin`, `LiveEnd`).

`BodiesZ` is from `SessionZ`, `PrefixZ` and `StopZ` (`bodiesZ_of`), `FinalZ` from `FinZ` and `StopZ` (`finalZ_of`),
and `pointFull_of_tableId` gives `PointFull` at any table a `ZkTab`'s is (`TableIdZ`), which the headline's is
(`tableIdZ_of_sample`). `shvzk_masked_fitted_parts` (within `εZk t`) and `shvzk_masked_fitted_parts_key` (within
`2^-128` under `hash-derived-key`) are the headlines at `SessionZ`, `PrefixZ`, `StopZ` and `FinZ`; `SessionZ`, `FinZ`
and the reading's half of `StopZ` are open.
-/

set_option autoImplicit false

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

/-! ## The two sessions -/

/-- **The table model's honest output** at the `ZkTab` `z`, Core's coins `c`, the witness `w` and the window's cell:
`outExe` at `czZk`, `witZk` and the cell read as the model's randomness and hidden salts (`cellRandZk`). -/
noncomputable def oZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    ((tabZk z.table t).T (czZk s t z.table c)).tab.View ⊕ ((tabZk z.table t).T (czZk s t z.table c)).tab.Cut :=
  outExe (tabZk z.table t) (czZk s t z.table c) (witZk z.table t w) (cellRandZk z c cell).1 (cellRandZk z c cell).2

/-- **What the reading's session reads from the model's output** (`srcOf`). -/
noncomputable def srcZk (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : ℕ → FlockComplete.TabSrc :=
  srcOf z.table t (czZk s t z.table c) (oZk s t z c w cell)

/-- **The reading's session**: `sessZk` on `srcZk`, the session `msgsZkR` reads. -/
noncomputable def cutRun (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) : Session :=
  sessZk s t c.2 (srcZk s t z c w cell)

/-- **The witness with its mask slot the cell's** (`maskW` at the one table, as `honestMsgA` runs it): the mask words
the honest prover draws from its tape (`maskTape`'s `mask`), where the table model draws them from its randomness. -/
noncomputable def maskWZ (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) :
    Claims.Flock.Wit :=
  FlockComplete.ZkTables.maskW #[t] w (maskTape cell).mask

/-- **The honest prover's session** at Core's answers: the pure masked session on the witness with its mask slot the
cell's (`maskWZ`), the session `honestMsgA` reads. -/
noncomputable def honRun (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) : Session :=
  FlockComplete.sessionSZk sha512 (liveAnswers s c.2) s.spec #[t] (maskWZ t w cell) (maskTape cell)

/-- **The reading's session stopped right after round `n`'s send** (the deployed `runCut` at our table). -/
noncomputable def cutZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) (c : Message × Live s)
    (w : Claims.Flock.Wit) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) : Session :=
  (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (srcZk s t z c w cell)).go #[]

/-- **The honest session answered by Core's coins and stopped right after round `n`'s send** (the deployed `runExe` at
our table, on `w`'s traces). -/
noncomputable def runZ (s : Setting) (t : _root_.Flock.Stmt) (c : Message × Live s) (w : Claims.Flock.Wit)
    (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ) : Session :=
  (FlockComplete.sessionPZk (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE s.spec
    (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) (FlockComplete.tracesOf #[t] (maskWZ t w cell))
    (maskTape cell)).go #[]

/-! ## The refusals seen before a round -/

/-- **Body `i` is read before every seen outer coin `1`**: no repetition whose second round's answer holds an outer
coin `1` has its third round at or before `i`. The bodies `msgsOfRun` reads where `StopsAt` is false. -/
def BodyOk (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (i : ℕ) : Prop :=
  ∀ q < 2, repAt s q + 2 ≤ i → ¬ OuterIn s t A q

/-- Repetition `q`'s claim points at Core's coins (`MaskRank.claimPoints` from its first round, the deployed
`ptsOpen`). -/
def ptsZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (q : ℕ) : Array (List _root_.Flock.F128) :=
  FlockComplete.MaskRank.claimPoints t.m t.c.kLog fun j e => liveCoin s ω (repAt s q + j) e

/-- Repetition `q`'s rank check's round, after its zerocheck's and lincheck's `m + k_log − 6` rounds (the deployed
`rankSlot`). -/
def rankSlotZ (s : Setting) (t : _root_.Flock.Stmt) (q : ℕ) : ℕ := repAt s q + (t.m + t.c.kLog - 6)

/-- **A throw that Core's coins before round `n` show** (the deployed `Thrown` at our table): at a repetition `q`, its
rank check over the mask slot's words, at repetition `0`'s claim points before its own at `q = 1`, with both checks'
rounds reached; its pair `ρ₀, ρ₁` both answered and dependent; or its `β` answered and zero. -/
def ThrownZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (n : ℕ) : Prop :=
  ∃ q < 2,
    (rankSlotZ s t 0 ≤ n ∧ rankSlotZ s t q ≤ n ∧
      FlockComplete.MaskRank.maskRankOk ((if q = 1 then ptsZ s t ω 0 else #[]) ++ ptsZ s t ω q)
        (Composed.maskWordsOf t) = false) ∨
    (∃ a, rhoOff s t = some a ∧ repAt s q + a + 1 < n ∧
      _root_.Flock.Zk.rhoIndependent (coreK s ω (repAt s q + a), coreK s ω (repAt s q + a + 1)) = false) ∨
    (∃ b, betaOff s t = some b ∧ repAt s q + b < n ∧ (liveCoin s ω (repAt s q + b) 0).isZero = true)

/-- **A refusal that Core's coins before round `n` show** (the deployed `Refused` at our table): an answered outer coin
`1`, or a throw (`ThrownZ`). -/
def RefBeforeZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (n : ℕ) : Prop :=
  (∃ q < 2, repAt s q + 1 < n ∧ OuterIn s t (liveAnswers s ω) q) ∨ ThrownZ s t ω n

/-! ## The context and the parts -/

/-- **The headline's setting**: a fitted masked setting at the plain profile's tag class and one table, `t` its
statement. Each part holds there. -/
def CtxZ (s : Setting) (t : _root_.Flock.Stmt) : Prop :=
  ∃ (p : Plain.Profile) (sample : Lean.Json), Verity.Flock.Masked.fitted p sample = .ok s ∧
    PlainTags s.profile.files.tags ∧ s.profile.files.count ≤ 1 ∧
    Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)

/-- **Table identification**: the headline's masked table (`maskedTable_of_setup`'s `y.table`, a
`SampleSetupZKH`'s) is a `ZkTab`'s, whose reading of the cell `cellRandZk` has fibers of one size. Both fix `t`'s
`--zk` schedule, and the table reads `stmtOf`, `schedOf`, `layOf` and `innerN` off it. A `ZkTab` needs `regs`, which a
witness satisfying `t` gives (`RegionsHold.of_satisfies`), so it is asked where one exists; without one every statement
here over the witnesses satisfying `t` is empty. -/
def TableIdZ (t : _root_.Flock.Stmt) {mPts : ℕ} (Tz : TabZK 𝔽 mPts) : Prop :=
  (∃ w, Traced t w) → ∃ z : ZkHidden.ZkTab t, t.mPts = mPts ∧ HEq z.table Tz

/-- **The stopped runs send the same bodies before a refusal is seen** (the deployed `SimSession` at our table): at
every witness satisfying `t`, Core's coins, cell and round `n` before which Core's coins show no refusal, the reading's
session stopped after round `n` sends the honest session's bodies, stopped there. From the commitments built from the
source's leaves (the deployed `SimCommit`) and, repetition by repetition, the PIOP, Ligerito and inner proof read from
the source (`HybridStep 0, 1, 2` through the x-free cores `repMix_zero_one`, `repMix_one_two` and `innerCut_alike`),
assembled as `simSession_of` does. -/
def SessionZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → (cutZ s t z c w cell n).2 = (runZ s t c w cell n).2

/-- **A run's early bodies are the stopped run's** (executable code only, the deployed `PrefixLive`): body `i ≤ n` of
the reading's session is its run stopped after round `n`'s, for `n` at most Core's rounds `N` (where `cutRun` itself
stops: the reading's session has no send count, so nothing is said of its unstopped run past `N`); and of the honest
session (answered by `asksS` at Core's answers, SHA-512 through `Claims.hOf`, `hOf_sha512`), the honest run stopped
there, and past `N` at every body (it sends at most `N`, `SendsFitZk`). -/
def PrefixZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n i : ℕ),
    (i ≤ n → n ≤ (answerCounts s).length → (cutRun s t z c w cell).2[i]? = (cutZ s t z c w cell n).2[i]?) ∧
      (i ≤ n ∨ (answerCounts s).length ≤ n → (honRun s t c w cell).2[i]? = (runZ s t c w cell n).2[i]?)

/-- **Neither session goes on past a seen throw** (the deployed `sessionPZk_rank_stop`, `sessionPZk_rho_stop`,
`sessionPZk_beta_stop`, and the cut's `piopCut`, `ligeritoCut`, `innerCut` making the same checks): where Core's coins
before round `i` show a throw, neither session sends body `i`, and neither returns. -/
def StopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    ThrownZ s t c.2 i →
      (cutRun s t z c w cell).2[i]? = none ∧ (honRun s t c w cell).2[i]? = none ∧
        (cutRun s t z c w cell).1.toOption = none ∧ (honRun s t c w cell).1.toOption = none

/-- **With no refusal seen the two sessions return the same** (the deployed `SimFin` and `LiveEnd` at our table): where
Core's coins show no refusal before the end of the run, the model admits them, its output is the view, and the
reading's session returns the honest session's record and proof files. -/
def FinZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ RefBeforeZ s t c.2 (answerCounts s).length →
      (cutRun s t z c w cell).1.toOption = (honRun s t c w cell).1.toOption

/-- **The bodies before a seen outer coin `1` are the same.** -/
def BodiesZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (i : ℕ),
    BodyOk s t (liveAnswers s c.2) i → (cutRun s t z c w cell).2[i]? = (honRun s t c w cell).2[i]?

/-- **With no outer coin `1` the two sessions return the same proof files, or neither returns.** -/
def FinalZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell),
    ¬ OuterOneZk s t c.2 → (cutRun s t z c w cell).1.toOption = (honRun s t c w cell).1.toOption

/-! ## `SessionZ`'s parts: the source's values, repetition by repetition -/

/-- The one table's setup (`tabsOf #[t]`'s first). -/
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

/-- The link's points at Core's coins (`sessionPZk`'s `points` at answer `0`, the deployed `ptsE`). -/
def ptsLZ (s : Setting) (ω : Live s) : Array (Array _root_.Flock.F128) :=
  (Array.range s.spec.points).map fun p => (Array.range s.spec.mPts).map fun i => liveCoin s ω 0 (p * s.spec.mPts + i)

/-- Repetition `r`'s earlier claim points at Core's coins: repetition `0`'s at `r = 1` (`priorOf`, the deployed
`priorE`). -/
def priorZ (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (r : ℕ) : Array (List _root_.Flock.F128) :=
  if r = 1 then ptsZ s t ω 0 else #[]

/-- **The commitments from the source's leaves** (the deployed `SimCommit` at our table): level 0's commitment built
from the source's leaves by tree position and the honest prover's (`commitPZk`) agree but their rows and salts, and
repetition `r`'s pads commitment from the source's pads leaves and the honest prover's (`innerCommitP`) agree but their
columns and salts, from any bodies. Both sides are erased: at an admitted coin the source is the view, which keeps the
opened rows and columns, and the bodies read only the commitments' caps, roots and layers. -/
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

/-- **The PIOP's values in the source** (the deployed `PiopSrcE` at our table, `HybridStep 0` through
`repMix_zero_one` and `piopCut_alike`): before a round `n` with no refusal seen, the table has at least `14` variables,
and repetition `r`'s source is at Core's coins from the repetition's first round on (`PiopSrc`), at the honest pads and
trace and the statement's extra claims. -/
def SrcPiopZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
      14 ≤ (stZ t).m ∧
      FlockComplete.PiopSrc (liveCoin s c.2) n (stZ t) (layZ t z) (padsZ t z cell r.val).h (trZ t w cell)
        ((srcZk s t z c w cell 0).rep r.val) extras (repAt s r.val)

/-- **Level 0's opening's values in the source** (the deployed `LigSrcE` at our table, `HybridStep 1` through
`repMix_one_two` and `ligeritoCut_alike`): before a round `n` with no refusal seen, wherever repetition `r`'s honest
PIOP returns from its first round, the source holds what the honest opening computes at Core's coins from the PIOP's
last send on (`LigHyp`). -/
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

/-- **The inner proof's values in the source** (the deployed `InnerSrcE` at our table, `HybridStep 2` through
`repMix_eq` and `innerCut_alike`): before a round `n` with no refusal seen, wherever the phases hybrids 2 and 3 share
(`innerPre`) reach repetition `r`'s inner proof after `L` bodies with the constraints `cons`, the source carries the
honest inner values at the honest pads (`InnerSrc`): `ρ`, `σ` at round `L`, the batched constraint and `τ`'s commitment
at round `L + 1`, and `Y` at round `L + 2`, each where its round is answered. -/
def SrcInnerZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  CtxZ s t → ∀ w, Traced t w → ∀ (c : Message × Live s) (cell : Claims.ZKMal.Masked.ExeCell) (n : ℕ),
    ¬ RefBeforeZ s t c.2 n → ∀ (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
      (ic : FlockComplete.InnerCommit) (extras : Array _root_.Flock.Claim),
      (stZ t).extra (ptsLZ s c.2) = .ok extras →
    ∀ l : Array Hash.Msg, l.size = repAt s r.val →
    ∀ o t' l', ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut (liveCoin s c.2) n) Claims.ZKMal.Masked.hsE
        (stZ t) z.sch z.tPad r.val dom (trZ t w cell) (FlockComplete.packed (trZ t w cell) (stZ t).m) cm0 extras
        (padsZ t z cell r.val) ic ((maskTape cell).extra 0) ((maskTape cell).lanePad 0) ((maskTape cell).salt 0 r.val)
        ((maskTape cell).nonce 0 r.val) (priorZ s t c.2 r.val) (FlockComplete.MaskRank.masksOf #[t])[0]!).run
        (_root_.Flock.Transcript.init #[] dom)).go l = (Except.ok (o, t'), l') →
      FlockComplete.SimInner.InnerSrc (liveCoin s c.2) n _root_.Flock.Sha512.hash (layZ t z) (padsZ t z cell r.val)
        o.2.2.2 ((srcZk s t z c w cell 0).rep r.val) l'.size

/-- **`SessionZ` from the source parts** (the deployed `simSession_of` at our table): the schedules, the commitments
from the source's leaves (`SrcCommitZ`), the link, and each repetition from its first round (`repAt`), from the cut's
rep (`repCut_mix0`) through the hybrids (`SrcPiopZ`, `SrcLigZ`, `SrcInnerZ`) to the honest rep (`repMix3_eq`), with
repetition `1`'s prior points repetition `0`'s (`priorZ`). Its content is the assembly. -/
def AssembleZ (s : Setting) (t : _root_.Flock.Stmt) (z : ZkHidden.ZkTab t) : Prop :=
  SrcCommitZ s t z → SrcPiopZ s t z → SrcLigZ s t z → SrcInnerZ s t z → SessionZ s t z

/-! ## The bodies and the frames from the parts -/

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

/-- **`BodiesZ` from the stopped runs**: at a body read before every seen outer coin `1`, a refusal seen before it is
a throw (`StopZ`: neither sends it), and otherwise the stopped runs at it agree (`SessionZ`), each the full run's there
(`PrefixZ`); past Core's rounds the reading's session is its run stopped at `N` (`cutRun_eq`), which sends the honest
session's bodies stopped there, the honest session's own. -/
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

/-- **`FinalZ` from the runs' ends**: with no outer coin `1`, a refusal seen in the run is a throw (`StopZ`: neither
returns), and otherwise the two return the same (`FinZ`). -/
theorem finalZ_of {z : ZkHidden.ZkTab t} (hF : FinZ s t z) (hT : StopZ s t z) : FinalZ s t z := by
  intro hc w hw c cell hO
  by_cases hR : RefBeforeZ s t c.2 (answerCounts s).length
  · rcases hR with ⟨q, hq, -, hI⟩ | hR
    · exact absurd ((outerOneZk_iff s t c.2).2 ⟨q, hq, hI⟩) hO
    · obtain ⟨-, -, h1, h2⟩ := hT hc w hw c cell _ hR
      rw [h1, h2]
  · exact hF hc w hw c cell hR

/-! ## `PointFull` from the parts -/

/-- **The two layouts agree where the bodies and the proofs do**: at a reply position not cut by `StopsAt`, the honest
reply's layout of two runs whose bodies before every seen outer coin `1` agree, and whose results agree where no outer
coin is `1`, is the same. -/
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
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    have e := hF (hfin (by omega))
    rcases R with ⟨r1, r2⟩
    rcases S with ⟨s1, s2⟩
    dsimp only at e ⊢
    cases r1 <;> cases s1 <;> simp only [Except.toOption, reduceCtorEq, Option.some.injEq] at e ⊢
    subst e
    rfl
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
    have e := hF (hfin (by omega))
    rcases R with ⟨r1, r2⟩
    rcases S with ⟨s1, s2⟩
    dsimp only at e ⊢
    cases r1 <;> cases s1 <;> simp only [Except.toOption, reduceCtorEq, Option.some.injEq] at e ⊢
    subst e
    rfl

/-- **`PointFull` from the parts** at a `ZkTab`'s table: the reading of the cell is `cellRandZk z` (fibers of one
size, `fibersEq_cellRandZk`); both messages are cut at `StopsAt` alike, and elsewhere the layouts agree
(`msgsOfRun_parts`) by `BodiesZ` and `FinalZ`. -/
theorem pointFull_of_parts (hc : CtxZ s t) (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
    (hL : 2 ≤ s.schedule.plan.length) (z : ZkHidden.ZkTab t) (hB : BodiesZ s t z) (hF : FinalZ s t z) :
    PointFull s t z.table := by
  refine ⟨cellRandZk z, fibersEq_cellRandZk z, fun w hwt c x k hk => ?_⟩
  unfold honestMsgA msgsZkR msgsZk
  by_cases hs : StopsAt s t (liveAnswers s c.2) k
  · rw [ite_eq_left hs, ite_eq_left hs]
  rw [ite_eq_right hs, ite_eq_right hs]
  exact (msgsOfRun_parts hp hw hL _ (fun i hi => (hB hc w hwt c x.2 i hi).symm)
    (fun hO => (hF hc w hwt c x.2 hO).symm) hk hs)

/-- **`PointFull` from the parts**, at any table a `ZkTab`'s is (`TableIdZ`), where a witness satisfies `t`. -/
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

/-! ## The headline's setting -/

/-- A fitted masked setting's repetition plan has at least two rounds (`plan_of_setting`: the replay's rounds lead
it). -/
theorem plan_two_of_fitted {p : Plain.Profile} {sample : Lean.Json}
    (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) : 2 ≤ s.schedule.plan.length := by
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨sch, tPad, -, -, -, hplan, -⟩ := plan_of_setting hset hs
  rw [hplan]
  simp [planZk, replayCoins_toList]

/-! ## The table -/

/-- **The headline's table is a `ZkTab`'s** (`TableIdZ`): a hidden-output `--zk` sample's table
(`SampleSetupZKH.table`) of `t` is `ZkTab.table` at the sample's schedule, the `ZkTab` built from the sample's
well-formedness and schedule, `t`'s shape, mask slot and whole-word regions, and the regions a witness satisfying `t`
holds. Field by field the two read the same statement, schedule and inner layout. -/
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

/-! ## The headline at the parts -/

/-- **The law at the headline's table, from the parts**: at a fitted masked setting, the masked table `y.table` of
`maskedTable_of_setup` is a `ZkTab`'s (`tableIdZ_of_sample`), so where every `ZkTab` of `t` meets the parts, `PointFull`
holds there (`pointFull_of_tableId`) and gives `LawZk`; with no witness satisfying `t`, `LawZk` is over none. -/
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

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, at the parts, at any hm96 hiding
gap**: `shvzk_masked_fitted_at`'s argument at the table `maskedTable_of_setup` gives, its law from the parts
(`lawZk_of_parts`). -/
theorem shvzk_masked_fitted_parts_at {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts,
        (∀ z : ZkHidden.ZkTab t, SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z) →
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨t, hs⟩ := setup_of_fitted h
  obtain ⟨-, -, y, hy, hM, -, hwf, hS⟩ := maskedTable_of_setup (n := 0) hT hc hs
  refine ⟨t, hs, y.table, fun hparts δ hT1 w0 => ?_⟩
  have hL := lawZk_of_parts h hT hc hs y hy hM hparts
  obtain ⟨-, -, -, -, ⟨c⟩, hC⟩ := coinedOf_setup_of Claims.ZKMal.Masked.PE y.table t hwf hS hM.1 hM.2
  have hz := y.hz
  rw [hy] at hz
  have hcard := card_leafPos_eq Claims.ZKMal.Masked.PE y.table t hz rfl
    (CoinsZK.mk (fun _ => default) (fun _ => default) c)
  have := shvzk_of_reading_at hC (readingZk s t y.table) t windowZk _ (witZk y.table t) (realizes_of_law hS hL)
    (publicRegions_of_setup hT hc hs y.table hwf hS) hT1 w0
  rw [hcard] at this
  exact this

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, within `εZk t = 2·nPreZk t·δ₁`, at the
parts** `SessionZ`, `PrefixZ`, `StopZ` and `FinZ` of every `ZkTab` of `t`: `shvzk_masked_fitted_parts_at` at the
pinned key's gap (`hm96Hiding_gap`). -/
theorem shvzk_masked_fitted_parts {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts,
        (∀ z : ZkHidden.ZkTab t, SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z) →
        ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts_at h hT hc
  exact ⟨t, hs, Tz, fun hP w0 => hK hP (FlockSoundness.CROnly.hm96Hiding_gap ZkView.My ZkView.saltHash) w0⟩

/-- **Within `2^-128` under `hash-derived-key`, at the parts**: `shvzk_masked_fitted_parts_at` at `δ = 2^-193`, the
table's at most `2^64` pre-final leaves proved (`nPreZk_le_of_fitted`, `εKey_le`). -/
theorem shvzk_masked_fitted_parts_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts,
        (∀ z : ZkHidden.ZkTab t, SessionZ s t z ∧ PrefixZ s t z ∧ StopZ s t z ∧ FinZ s t z) →
        ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_parts_at h hT hc
  refine ⟨t, hs, Tz, fun hP w0 => ?_⟩
  intro u
  obtain ⟨S, hS, hcl⟩ := hK hP hKey w0 u
  exact ⟨S, hS, fun c w hw => (hcl c w hw).mono (εKey_le (nPreZk_le_of_fitted h hT hc hs))⟩

end FlockArgument.Masked
