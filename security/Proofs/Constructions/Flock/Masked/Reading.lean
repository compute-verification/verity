module

public import Proofs.Constructions.Flock.Masked.Zk
public import Proofs.Constructions.Flock.Masked.Prover
public import Proofs.Flock.SessionLoop.FinPoints
public import Mathlib.Util.TermReduce

/-!
# The concrete reading of the masked table model at Core's coins

`readingZk` reads the model's coins off Core's answers (`czZk`) and the executable's messages off the model's output
(`msgsZkR`), refusing where the honest prover does. `shvzk_masked_fitted_at`: special honest-verifier zero knowledge at
this reading, wherever its distribution is the honest run's (`LawZk`).
-/

@[expose] public section

namespace FlockArgument.Masked

open Verity Verity.Flock Verity.Flock.Argument FlockArgument FlockDeploy
open FlockSoundness FlockSoundness.Discharge FlockSoundness.Discharge.Composed FlockSoundness.Discharge.ZkEveryCoin
open FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge.ZkSession
open Rounds (Message History)
open scoped ENNReal

local notation "𝔽" => FlockLevel3.GF128

set_option synthInstance.maxSize 100000
set_option synthInstance.maxHeartbeats 1000000 -- instance search over the view's and the randomness's product types

/-- Element `e` of repetition `q`'s round `k`. -/
def repCoin (s : Setting) (ω : Live s) (q k e : ℕ) : _root_.Flock.F128 := liveCoin s ω (repAt s q + k) e

/-- Element `e` of repetition `q`'s round `f sch` after its PIOP rounds. -/
def ligCoin (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (q : ℕ) (f : _root_.Flock.Schedule → ℕ) (e : ℕ) :
    _root_.Flock.F128 :=
  repCoin s ω q (ligOff s t f) e

/-- The `F256` coin of answer `j`: its elements `0` and `1`. -/
def coreK (s : Setting) (ω : Live s) (j : ℕ) : _root_.Flock.F256 := ⟨liveCoin s ω j 0, liveCoin s ω j 1⟩

/-- Level 0 of `t`'s `--zk` schedule. -/
def lv0Zk (t : _root_.Flock.Stmt) : _root_.Flock.Level :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => sch.levels.getD 0 default
  | .error _ => default

/-- Repetition `q`'s level-0 query positions at Core's coins, drawn in Ligerito's round `k₀ + 8`. -/
def q0Zk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (q : ℕ) : Array ℕ :=
  _root_.Flock.positions (lv0Zk t)
    ((Array.range (lv0Zk t).q).map fun e => ligCoin s t ω q (fun sch => sch.k0 + 8) e)

variable {mPts : ℕ}

/-- The table's other coins at Core's coins, each at the session's round for it. -/
def restZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (ω : Live s) : RestOf Tz t :=
  Claims.ZKMal.Masked.restOf Tz t (liveCoin s ω) s.spec.mPts (fun r => repAt s r.val)
    (fun r => repAt s r.val + (ligOff s t (fun _ => 0) - 1)) (fun r => repCoin s ω r.val 1)
    (fun r => ligCoin s t ω r.val) (fun r f => coreK s ω (repAt s r.val + ligOff s t f)) (fun r => q0Zk s t ω r.val)

/-- The table's coin vector at Core's coins `(first, ω)`: `β` and `ρ` at the rounds `RefusedZk` reads, and the other
coins `restZk`. -/
def czZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) :
    CoinsZK (coinedOf Claims.ZKMal.Masked.PE Tz t).Rest where
  beta r := repCoin s c.2 r.val (betaOff s t) 0
  rho r := (coreK s c.2 (repAt s r.val + rhoOff s t), coreK s c.2 (repAt s r.val + rhoOff s t + 1))
  rest := (restZk s t Tz c.2 : RestOf Tz t)

section Messages

/-- The masked table at the deployed prover. -/
noncomputable abbrev tabZk (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) : CoinedSetup :=
  coinedOf Claims.ZKMal.Masked.PE Tz t

variable (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) (cz : CoinsZK (tabZk Tz t).Rest)

/-- Repetition `r`'s pads leaf at tree position `q` of a cut. -/
noncomputable def padLeafC (cut : ((tabZk Tz t).T cz).tab.Cut) (r : Fin 2) (q : ℕ) : ByteArray :=
  beta% delta% Claims.ZKMal.Masked.treeAt (((tabZk Tz t).T cz).sP r) ByteArray.empty (cut.leavesP r).1
    (cut.leavesP r).2 q

/-- Level 0's leaf at tree position `q` of a cut. -/
noncomputable def leafAtC (cut : ((tabZk Tz t).T cz).tab.Cut) (q : ℕ) : ByteArray :=
  beta% delta% Claims.ZKMal.Masked.treeAt ((tabZk Tz t).T cz).s0 ByteArray.empty cut.leaves0.1 cut.leaves0.2 q

/-- What repetition `r`'s messages read from a cut. -/
noncomputable def repSrcC (cut : ((tabZk Tz t).T cz).tab.Cut) (r : Fin 2) : FlockComplete.RepSrc :=
  beta% delta% Claims.ZKMal.Masked.repSrcOf cut r (Claims.ZKMal.Masked.blobSalt Tz.sch.levels
    ((((cut.lig r : Option VLOf)).map Prod.snd).getD ByteArray.empty)) (padLeafC Tz t cz cut r)

/-- What the table's messages read from a cut: level 0's leaves by tree position and each repetition's source. -/
noncomputable def tabSrcCutC (cut : ((tabZk Tz t).T cz).tab.Cut) (i : ℕ) : FlockComplete.TabSrc :=
  if i = 0 then
    { leaf0 := leafAtC Tz t cz cut
      row0 := fun _ => #[]
      salt0 := fun _ => ByteArray.empty
      rep := fun r => if hr : r < 2 then repSrcC Tz t cz cut ⟨r, hr⟩ else default }
  else default

/-- A value of level 0's opened positions at tree position `q`, `d` elsewhere. -/
noncomputable def at0C {α : Type} (d : α) (f : Fin (tabZk Tz t).z.nS → α) (q : ℕ) : α :=
  beta% delta% Claims.ZKMal.Masked.treeAt ((tabZk Tz t).T cz).s0 d f (fun _ => d) q

/-- A value of repetition `r`'s opened pads positions at tree position `q`, `d` elsewhere. -/
noncomputable def atPC (r : Fin 2) {α : Type} (d : α) (f : Fin (tabZk Tz t).z.nQ → α) (q : ℕ) : α :=
  beta% delta% Claims.ZKMal.Masked.treeAt (((tabZk Tz t).T cz).sP r) d f (fun _ => d) q

/-- What the table's messages read from a view: the view as a cut, level 0's opened rows and salts, and each
repetition's `τ`, its salt and the pads' opened columns and salts. -/
noncomputable def tabSrcViewC (v : ((tabZk Tz t).T cz).tab.View) (i : ℕ) : FlockComplete.TabSrc :=
  if i = 0 then
    beta% delta% Claims.ZKMal.Masked.tabSrcOpen v (tabSrcCutC Tz t cz (Claims.ZKMal.Masked.viewCut v) i)
      (@at0C _ Tz t cz) (@atPC _ Tz t cz)
  else default

/-- The source of a table output: a view's, or a cut's where the prover stopped. -/
noncomputable def srcOf (o : ((tabZk Tz t).T cz).tab.View ⊕ ((tabZk Tz t).T cz).tab.Cut) : ℕ → FlockComplete.TabSrc :=
  match o with
  | .inl v => tabSrcViewC Tz t cz v
  | .inr cut => tabSrcCutC Tz t cz cut

end Messages

/-- The masked session read from a source, every send `j` answered by Core's answer `j`. -/
def sessZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (src : ℕ → FlockComplete.TabSrc) : Session :=
  (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s ω) (answerCounts s).length)
    Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) src).go #[]

/-- The message at each position, at Core's coins `c` and the nonce `n`: the honest reply's layout of the masked session
read from the table's output `o`. -/
noncomputable def msgsZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (n : Nonce)
    (o : ((tabZk Tz t).T (czZk s t Tz c)).tab.View ⊕ ((tabZk Tz t).T (czZk s t Tz c)).tab.Cut) : ℕ → Option Message :=
  msgsOfRun s ⟨Array.ofFn n⟩ (sessZk s t c.2 (srcOf Tz t (czZk s t Tz c) o))

open Classical in
/-- `msgsZk`, sending nothing once a repetition's outer coins hold a `1`, as the honest prover does. -/
noncomputable def msgsZkR (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (n : Nonce)
    (o : ((tabZk Tz t).T (czZk s t Tz c)).tab.View ⊕ ((tabZk Tz t).T (czZk s t Tz c)).tab.Cut) (p : ℕ) :
    Option Message :=
  if StopsAt s t (liveAnswers s c.2) p then none else msgsZk s t Tz c n o p

/-- The concrete reading of the masked table model at Core's coins. -/
noncomputable def readingZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : CoreReading (tabZk Tz t) s :=
  ⟨czZk s t Tz, msgsZkR s t Tz⟩

/-- The model's witness of a run's witness: its packed table at the table's size. -/
noncomputable def witZk (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : Witness (tabZk Tz t).S.m :=
  _root_.Flock.Readable.zOf 1 w 0 (tabZk Tz t).S.m

/-- A witness satisfying `t` gives a valid model witness, at a masked table over `t`'s statement. -/
theorem valid_witZk {Tz : TabZK 𝔽 mPts} {t : _root_.Flock.Stmt} {hwf : StmtWF t}
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) {w : Claims.Flock.Wit} (hw : Traced t w) :
    (tabZk Tz t).Valid (witZk Tz t w) := by
  obtain ⟨_, hsat⟩ := hw
  show Tz.S.Satisfies (_root_.Flock.Readable.zOf 1 w 0 Tz.S.m)
  rw [hS]
  exact hsat

/-- On every witness satisfying `t` and at every coin vector, the honest prover's run, over its uniform tape, has the
distribution of Core's run against a uniform nonce and the honest table output read by `msgsZkR`. -/
def LawZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∀ w, Traced t w → ∀ c : Message × Live s,
    (PMF.uniformOfFintype windowZk.Tp).map (fun x => viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2) =
      (PMF.uniformOfFintype (Nonce × (((tabZk Tz t).T (czZk s t Tz c)).tab.Rand ×
          (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)))).map fun p =>
        viewZk s (replyOf (msgsZkR s t Tz c p.1 (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) p.2.1 p.2.2)))
          c.1 c.2

/-- The model's region values are public at a context's table. -/
theorem CtxZ.publicRegions {s : Setting} {t : _root_.Flock.Stmt} (hc : CtxZ s t) (Tz : TabZK 𝔽 mPts) (hwf : StmtWF t)
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) : PublicRegions Claims.ZKMal.Masked.PE Tz t :=
  coinedOf_reg Claims.ZKMal.Masked.PE Tz t hwf hc.wf.2 hS
    (setupHidden_whole (masked_setupHidden hc.plain hc.one hc.setup).1)

/-- Special honest-verifier zero knowledge of masked Flock at Core's run and the concrete reading, within `2·nPreZk t·δ`
where hm96 hides at `δ` and `LawZk` holds. The simulator reads no witness. -/
theorem shvzk_masked_fitted_at {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧ (LawZk s t y.table →
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        ShvzkWithin t windowZk (honestReplyZkR sha512 s t) (viewZk s) (simZk (readingZk s t y.table) w0)
          (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨t, H⟩ := CtxZ.of_fitted h hT hc
  obtain ⟨-, -, y, hy, hM, -, hwf, hS⟩ := maskedTable_of_setup (n := 0) hT hc H.setup
  refine ⟨t, H.setup, y, hy, fun hL δ hT1 w0 => ?_⟩
  obtain ⟨-, -, -, -, ⟨c⟩, hC⟩ := coinedOf_setup_of Claims.ZKMal.Masked.PE y.table t hwf hS hM.1 hM.2
  have hz := y.hz
  rw [hy] at hz
  have hcard := card_leafPos_eq Claims.ZKMal.Masked.PE y.table t hz rfl
    (CoinsZK.mk (fun _ => default) (fun _ => default) c)
  have := shvzk_of_reading_at hC (readingZk s t y.table) t windowZk _ (witZk y.table t)
    ⟨fun _ hw => valid_witZk hS hw, hL⟩ (H.publicRegions y.table hwf hS) hT1 w0
  rw [hcard] at this
  exact this

/-- A context's table has at most `2^64` pre-final leaves. -/
theorem CtxZ.nPreZk_le {s : Setting} {t : _root_.Flock.Stmt} (hc : CtxZ s t) : nPreZk t ≤ 2 ^ 64 :=
  let ⟨_, _, _, _, h2, _⟩ := hc.plan
  Masked.nPreZk_le h2 hc.wf.1.hk

end FlockArgument.Masked
