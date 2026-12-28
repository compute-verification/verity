import Proofs.Flock.Argument.Masked.Zk
import Proofs.Flock.Argument.Masked.Prover

/-!
# The concrete reading of the masked table model at Core's coins

`readingZk` reads the model's coins off Core's answers (`czZk`) and the executable's messages off the model's output
(`msgsZkR`), refusing where the honest prover does. `shvzk_masked_fitted_at`: special honest-verifier zero knowledge at
this reading, wherever its distribution is the honest run's (`LawZk`).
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

/-- A repetition's round `f sch` after its PIOP rounds, at `t`'s `--zk` schedule; `0` where it has none. -/
def ligOff (s : Setting) (t : _root_.Flock.Stmt) (f : _root_.Flock.Schedule → ℕ) : ℕ :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => FlockComplete.piopRoundsZk s.spec t + f sch
  | .error _ => 0

/-- `RefusedZk`'s `ρ` round is `ligOff`'s at `k₀ + 2`. -/
theorem rhoOff_eq {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tp : ℕ}
    (h : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tp)) :
    rhoOff s t = some (ligOff s t fun sch => sch.k0 + 2) := by
  unfold rhoOff ligOff
  rw [h]

/-- `RefusedZk`'s `β` round is `ligOff`'s at the inner proof's round `2`. -/
theorem betaOff_eq {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tp : ℕ}
    (h : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tp)) :
    betaOff s t = some (ligOff s t (Claims.ZKMal.Masked.innerOff 2)) := by
  unfold betaOff ligOff Claims.ZKMal.Masked.innerOff
  rw [h]
  simp only [Nat.add_assoc]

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
def restZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (ω : Live s) : RestOf Tz t where
  link p i := liveCoin s ω 0 (p.val * s.spec.mPts + i.val)
  q0s r i := ⟨(q0Zk s t ω r.val)[i.val]! % 2 ^ Tz.sch.level₀.logLen, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
  rSkip r i := repCoin s ω r.val 0 i.val
  rOuter r i := repCoin s ω r.val 1 i.val
  zc r := repCoin s ω r.val 2 0
  rho r i := repCoin s ω r.val (3 + i.val) 0
  lcAlpha r := repCoin s ω r.val (3 + (t.m - 6)) 0
  lcBeta r := repCoin s ω r.val (4 + (t.m - 6)) 0
  ts r i := repCoin s ω r.val (5 + (t.m - 6) + i.val) 0
  rPrime r := repCoin s ω r.val (5 + (t.m - 6) + (t.c.kLog - 6)) 0
  rpp r k i := repCoin s ω r.val (6 + (t.m - 6) + (t.c.kLog - 6) + k.val) i.val
  rsGamma r k := repCoin s ω r.val (ligOff s t (fun _ => 0) - 1) k.val
  oodPt r _ i := ligCoin s t ω r.val (fun _ => 0) i.val
  ood r _ := ligCoin s t ω r.val (fun _ => 1) 0
  lane r l := coreK s ω (repAt s r.val + ligOff s t fun _ => 2 + l.val)
  ligZ r l u i := ligCoin s t ω r.val (fun sch => sch.k0 + 4 + 11 * l.val + 2 * u.val) i.val
  ligZB r l u := ligCoin s t ω r.val (fun sch => sch.k0 + 5 + 11 * l.val + 2 * u.val) 0
  ligAlpha0 r i := ligCoin s t ω r.val (fun sch => sch.k0 + 9) i.val
  ligB0 r := ligCoin s t ω r.val (fun sch => sch.k0 + 10) 0
  ligFold r i f := coreK s ω (repAt s r.val + ligOff s t (Claims.ZKMal.Masked.foldOff i.val f.val))
  ligQ r i e := ligCoin s t ω r.val (Claims.ZKMal.Masked.lastOff i.val 4 8) e.val
  ligAlpha r i e := ligCoin s t ω r.val (Claims.ZKMal.Masked.lastOff i.val 5 9) e.val
  ligB r i := ligCoin s t ω r.val (Claims.ZKMal.Masked.lastOff i.val 6 10) 0
  zeta r := ligCoin s t ω r.val (Claims.ZKMal.Masked.innerOff 0) 0
  gammas r g := ligCoin s t ω r.val (Claims.ZKMal.Masked.innerOff 1) g.val
  qP r e := ligCoin s t ω r.val (Claims.ZKMal.Masked.innerOff 3) e.val

/-- The table's coin vector at Core's coins `(first, ω)`: `β` and `ρ` at the rounds `RefusedZk` reads, and the other
coins `restZk`. -/
def czZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) :
    CoinsZK (coinedOf Claims.ZKMal.Masked.PE Tz t).Rest where
  beta r := repCoin s c.2 r.val ((betaOff s t).getD 0) 0
  rho r := (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1))
  rest := (restZk s t Tz c.2 : RestOf Tz t)

/-- `czZk` reads `β`, `ρ` and the outer coins where `RefusedZk` does. -/
theorem czZk_reads (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (q : Fin 2) :
    (czZk s t Tz c).beta q = liveCoin s c.2 (repAt s q.val + (betaOff s t).getD 0) 0 ∧
      ((czZk s t Tz c).rho q).1 = ⟨liveCoin s c.2 (repAt s q.val + (rhoOff s t).getD 0) 0,
        liveCoin s c.2 (repAt s q.val + (rhoOff s t).getD 0) 1⟩ ∧
      ∀ i, (czZk s t Tz c).rest.rOuter q i = liveCoin s c.2 (repAt s q.val + 1) i.val :=
  ⟨rfl, rfl, fun _ => rfl⟩

section Messages

/-- The masked table at the deployed prover. -/
noncomputable abbrev tabZk (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) : CoinedSetup :=
  coinedOf Claims.ZKMal.Masked.PE Tz t

variable (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) (cz : CoinsZK (tabZk Tz t).Rest)

/-- Repetition `r`'s pads leaf at tree position `q` of a cut. -/
noncomputable def padLeafC (cut : ((tabZk Tz t).T cz).tab.Cut) (r : Fin 2) (q : ℕ) : ByteArray :=
  if hq : q < (tabZk Tz t).z.nQ + (tabZk Tz t).z.nPU then
    match (((tabZk Tz t).T cz).sP r).symm ⟨q, hq⟩ with
    | .inl a => (cut.leavesP r).1 a
    | .inr u => (cut.leavesP r).2 u
  else ByteArray.empty

/-- Level 0's leaf at tree position `q` of a cut. -/
noncomputable def leafAtC (cut : ((tabZk Tz t).T cz).tab.Cut) (q : ℕ) : ByteArray :=
  if hq : q < (tabZk Tz t).z.nS + (tabZk Tz t).z.nU then
    match ((tabZk Tz t).T cz).s0.symm ⟨q, hq⟩ with
    | .inl a => cut.leaves0.1 a
    | .inr u => cut.leaves0.2 u
  else ByteArray.empty

/-- What repetition `r`'s messages read from a cut. -/
noncomputable def repSrcC (cut : ((tabZk Tz t).T cz).tab.Cut) (r : Fin 2) : FlockComplete.RepSrc where
  masked n := if h : n < ((tabZk Tz t).T cz).tab.nE then FlockLevel3.GF128.val (cut.masked r ⟨n, h⟩) else 0
  sv k :=
    if k < 2 then
      if h : 2 * r.val + k < ((tabZk Tz t).T cz).tab.nC then
        match cut.sHat ⟨2 * r.val + k, h⟩ with
        | some s => Array.ofFn fun v => FlockLevel3.GF128.val (s v)
        | none => #[]
      else #[]
    else if h : k - 2 < ((tabZk Tz t).T cz).tab.nR then
      Array.ofFn fun v => FlockLevel3.GF128.val (cut.sReg ⟨k - 2, h⟩ v)
    else #[]
  y1 := match cut.y1 r with
    | some f => Array.ofFn fun c => Claims.ZKMal.Masked.kVal (f c)
    | none => #[]
  ybar := Array.ofFn fun i => Claims.ZKMal.Masked.kVal (cut.ybar r i)
  hiSalt := Claims.ZKMal.Masked.blobSalt Tz.sch.levels
    ((((cut.lig r : Option VLOf)).map Prod.snd).getD ByteArray.empty)
  rhoIn := FlockLevel3.GF128.val (cut.inner r).1
  sigmaIn := FlockLevel3.GF128.val (cut.inner r).2
  tauCom := cut.tauCom r
  y := match cut.Y1 r with
    | some Y1 => Array.ofFn (Claims.ZKMal.Masked.yAt Y1 (cut.Y2 r))
    | none => #[]
  padLeaf := padLeafC Tz t cz cut r
  tau := 0
  tauSalt := ByteArray.empty
  ch _ := 0
  cm _ := 0
  padSalt _ := ByteArray.empty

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
  if hq : q < (tabZk Tz t).z.nS + (tabZk Tz t).z.nU then
    match ((tabZk Tz t).T cz).s0.symm ⟨q, hq⟩ with
    | .inl a => f a
    | .inr _ => d
  else d

/-- A value of repetition `r`'s opened pads positions at tree position `q`, `d` elsewhere. -/
noncomputable def atPC (r : Fin 2) {α : Type} (d : α) (f : Fin (tabZk Tz t).z.nQ → α) (q : ℕ) : α :=
  if hq : q < (tabZk Tz t).z.nQ + (tabZk Tz t).z.nPU then
    match (((tabZk Tz t).T cz).sP r).symm ⟨q, hq⟩ with
    | .inl a => f a
    | .inr _ => d
  else d

/-- What the table's messages read from a view: the view as a cut, level 0's opened rows and salts, and each
repetition's `τ`, its salt and the pads' opened columns and salts. -/
noncomputable def tabSrcViewC (v : ((tabZk Tz t).T cz).tab.View) (i : ℕ) : FlockComplete.TabSrc :=
  if i = 0 then
    { tabSrcCutC Tz t cz (Claims.ZKMal.Masked.viewCut v) i with
      row0 := at0C Tz t cz #[] fun a => ZkView.row0 (v.rows a, v.xrows a)
      salt0 := at0C Tz t cz ByteArray.empty fun a => ZkView.saltBytes (v.salts0 a)
      rep := fun r => if hr : r < 2 then
        { (tabSrcCutC Tz t cz (Claims.ZKMal.Masked.viewCut v) i).rep r with
          tau := FlockLevel3.GF128.val (v.tau ⟨r, hr⟩)
          tauSalt := ZkView.saltBytes (v.ytau ⟨r, hr⟩)
          ch := atPC Tz t cz ⟨r, hr⟩ 0 fun a => FlockLevel3.GF128.val (v.ch ⟨r, hr⟩ a)
          cm := atPC Tz t cz ⟨r, hr⟩ 0 fun a => FlockLevel3.GF128.val (v.cm ⟨r, hr⟩ a)
          padSalt := atPC Tz t cz ⟨r, hr⟩ ByteArray.empty fun a => ZkView.saltBytes (v.saltsP ⟨r, hr⟩ a) }
        else default }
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

/-- The concrete reading realizes the honest prover's run, where `LawZk` holds. -/
theorem realizes_of_law {s : Setting} {Tz : TabZK 𝔽 mPts} {t : _root_.Flock.Stmt} {hwf : StmtWF t}
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) (hL : LawZk s t Tz) :
    Realizes (readingZk s t Tz) t windowZk (fun w ρ => honestReplyZkR sha512 s t w ρ) (witZk Tz t) :=
  ⟨fun _ hw => valid_witZk hS hw, hL⟩

/-- The model's region values are public at a fitted masked session's table. -/
theorem publicRegions_of_setup {p : Plain.Profile} {sample : Lean.Json} {spec : _root_.Flock.SessionSpec}
    {t : _root_.Flock.Stmt} {mPts : ℕ} (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (Tz : TabZK 𝔽 mPts) (hwf : StmtWF t)
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) : PublicRegions Claims.ZKMal.Masked.PE Tz t := by
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hc hs
  obtain ⟨-, hr⟩ := HiddenExec.setupHidden_wf hst
  exact coinedOf_reg Claims.ZKMal.Masked.PE Tz t hwf hr hS (setupHidden_whole hst)

/-- Special honest-verifier zero knowledge of masked Flock at Core's run and the concrete reading, within `2·nPreZk t·δ`
where hm96 hides at `δ` and `LawZk` holds. The simulator reads no witness. -/
theorem shvzk_masked_fitted_at {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : ZkHidden.SampleSetupZKH (Recursion.Witness.toExec s.profile.files) s.spec.mPts (∅ : Finset (Fin 0))
        (_root_.Flock.norm s.sample), y.x.st = t ∧ (LawZk s t y.table →
        ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ → ∀ w0 : Witness (tabZk y.table t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t y.table) w0) (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ))) := by
  obtain ⟨t, hs⟩ := setup_of_fitted h
  obtain ⟨-, -, y, hy, hM, -, hwf, hS⟩ := maskedTable_of_setup (n := 0) hT hc hs
  refine ⟨t, hs, y, hy, fun hL δ hT1 w0 => ?_⟩
  obtain ⟨-, -, -, -, ⟨c⟩, hC⟩ := coinedOf_setup_of Claims.ZKMal.Masked.PE y.table t hwf hS hM.1 hM.2
  have hz := y.hz
  rw [hy] at hz
  have hcard := card_leafPos_eq Claims.ZKMal.Masked.PE y.table t hz rfl
    (CoinsZK.mk (fun _ => default) (fun _ => default) c)
  have := shvzk_of_reading_at hC (readingZk s t y.table) t windowZk _ (witZk y.table t) (realizes_of_law hS hL)
    (publicRegions_of_setup hT hc hs y.table hwf hS) hT1 w0
  rw [hcard] at this
  exact this

/-- At `δ = 2^-193`, the gap `hash-derived-key` gives, the error is at most `2^-128` for a table of at most `2^64`
pre-final leaves. -/
theorem εKey_le {t : _root_.Flock.Stmt} (hn : nPreZk t ≤ 2 ^ 64) :
    2 * (nPreZk t : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
  have hn' : (nPreZk t : ℝ≥0∞) ≤ (2 : ℝ≥0∞) ^ (64 : ℕ) := by exact_mod_cast hn
  calc 2 * (nPreZk t : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) ≤ 2 * (2 : ℝ≥0∞) ^ (64 : ℕ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by
        gcongr
    _ = (2 : ℝ≥0∞) ^ ((65 : ℕ) : ℤ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by rw [zpow_natCast]; ring
    _ = (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
        rw [← ENNReal.zpow_add (by norm_num) (by norm_num)]
        norm_num

/-- A fitted masked session's table has at most `2^64` pre-final leaves. -/
theorem nPreZk_le_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting} {t : _root_.Flock.Stmt}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    nPreZk t ≤ 2 ^ 64 := by
  obtain ⟨b, hset, -⟩ := settingWith_of_fitted Verity.Flock.Masked.ops h
  obtain ⟨-, -, -, h1, h2, -⟩ := plan_of_setting hset hs
  obtain ⟨-, -, -, -, -, -, hwf, -⟩ := maskedTable_of_setup (n := 0) hT hc hs
  exact nPreZk_le h1 h2 hwf.hk

end FlockArgument.Masked
