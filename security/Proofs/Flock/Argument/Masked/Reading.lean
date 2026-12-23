import Proofs.Flock.Argument.Masked.Zk

/-!
# The concrete reading of the masked table model at Core's coins

`Masked/Zk.lean` states SHVZK of the masked run for any reading of the table model (`CoreReading`). This module gives
the one reading the executable's messages are read by, at the deployed Ligerito prover of levels ≥ 1
(`Claims.ZKMal.Masked.PE`, `ofSalts PcExe`).

* `czZk s t Tz`: **the table's coin vector at Core's coins**, every field the element of Core's answer the masked session
  reads it at (`liveCoin`): answer `0` the link points, repetition `q`'s replay rounds from `repAt s q`, its Ligerito and
  inner rounds from `repAt s q + ligOff s t f` (`ligOff`: after `piopRoundsZk`), `β` at `betaOff`, `ρ` at `rhoOff`, the
  level-0 query positions through `Flock.positions` at level 0 of `Zk.schedule`. Field by field the deployed plan's
  `Claims.ZKMal.Masked.restAt` (`czRaw`), with the deployed coin vector's rounds read at Core's answers; its rounds draw
  the masked plan's counts, `planZk`'s replay and tail (`czZk_rounds`).
* `msgsZk s t Tz`: **each position's message** from the nonce and the table's output: the nonce at `0`, the cap's root at
  `2`, the round bodies at `5 + 2j`, the two proof frames last (`msgsOfRun`, which is `honestReplyWith` at a fixed
  session, `replyOf_msgsOfRun`), of `sessionCut` answered by Core's coins (`sessZk`) on the source a view or a cut gives
  (`tabSrcViewC`, `tabSrcCutC`: `Claims.ZKMal.Masked.tabSrcView`, `tabSrcCut` at one table, `repSrcCut_eq`).
* `honestReplyZkR`: **the honest masked prover refusing an outer coin `1`**, as the deployed frame does
  (`refuse_outer`): `honestReplyZk`, sending nothing once a repetition's second round is answered with a zerocheck outer
  coin `1` (`StopsAt`). The pure session goes on there to the inner proof, whose batched constraint the honest pads miss
  by a witness-dependent amount, while the model's cut sends every guarded message (`sentAt` reads no outer coin) and
  `sessionCut` checks no batched constraint; so at such a coin `honestReplyZk`'s view is not the model's, and it is
  `honestReplyZkR` whose run is simulated. `msgsZkR`: `msgsZk` refusing at the same positions, read off Core's coins.
* `readingZk s t Tz` (`czZk`, `msgsZkR`), and `shvzk_masked_fitted`: SHVZK at a fitted masked session for
  `honestReplyZkR` and the one simulator `simZk (readingZk s t y.table) w0`, from `Realizes` at that reading and
  `PublicRegions` at `PE`. `shvzk_masked_fitted_key`: within `2^-128` under `hash-derived-key`, the table's at most
  `2^64` pre-final leaves proved (`nPreZk_le_of_fitted`).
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

/-! ## The coins -/

/-- **A repetition's round `f sch` after its PIOP rounds** (`piopRoundsZk`), at `t`'s `--zk` schedule; `0` where it has
none. Repetition `q`'s round is `repAt s q + ligOff s t f`. -/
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

/-- `RefusedZk`'s `β` round is `ligOff`'s at `Claims.ZKMal.Masked.innerOff 2`. -/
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

/-- **The `F256` coin of answer `j`**: its elements `0` and `1` (`sampleKP`, `Claims.ZKMal.Masked.kAt`). -/
def coreK (s : Setting) (ω : Live s) (j : ℕ) : _root_.Flock.F256 := ⟨liveCoin s ω j 0, liveCoin s ω j 1⟩

/-- Level 0 of `t`'s `--zk` schedule (`Claims.ZKMal.Masked.lv0`). -/
def lv0Zk (t : _root_.Flock.Stmt) : _root_.Flock.Level :=
  match _root_.Flock.Zk.schedule t.wideLeaf t.m with
  | .ok (sch, _) => sch.levels.getD 0 default
  | .error _ => default

/-- **Repetition `q`'s level-0 query positions** at Core's coins: `positions` of level 0 at the query coins, Ligerito's
round `k₀ + 8` (`Claims.ZKMal.Masked.q0At`). -/
def q0Zk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (q : ℕ) : Array ℕ :=
  _root_.Flock.positions (lv0Zk t)
    ((Array.range (lv0Zk t).q).map fun e => ligCoin s t ω q (fun sch => sch.k0 + 8) e)

variable {mPts : ℕ}

/-- **The table's other coins at Core's coins**, each at the session's round for it, `Claims.ZKMal.Masked.restAt`'s
layout read at Core's answers (`repAt` for the repetition's first round). -/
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

/-- **The concrete coin reading**: at Core's coins `(first, ω)`, each repetition's `β` at `betaOff` and `ρ` at `rhoOff`
(the rounds `RefusedZk` reads), and the other coins `restZk`. -/
def czZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) :
    CoinsZK (coinedOf Claims.ZKMal.Masked.PE Tz t).Rest where
  beta r := repCoin s c.2 r.val ((betaOff s t).getD 0) 0
  rho r := (coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0), coreK s c.2 (repAt s r.val + (rhoOff s t).getD 0 + 1))
  rest := (restZk s t Tz c.2 : RestOf Tz t)

/-- **`czZk` reads `RefusedZk`'s coins**: `β` is element `0` of `betaOff`'s round and `ρ`'s first coordinate's elements
are `rhoOff`'s, both repetitions, and the outer coins are element `i` of the second round. -/
theorem czZk_reads (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (q : Fin 2) :
    (czZk s t Tz c).beta q = liveCoin s c.2 (repAt s q.val + (betaOff s t).getD 0) 0 ∧
      ((czZk s t Tz c).rho q).1 = ⟨liveCoin s c.2 (repAt s q.val + (rhoOff s t).getD 0) 0,
        liveCoin s c.2 (repAt s q.val + (rhoOff s t).getD 0) 1⟩ ∧
      ∀ i, (czZk s t Tz c).rest.rOuter q i = liveCoin s c.2 (repAt s q.val + 1) i.val :=
  ⟨rfl, rfl, fun _ => rfl⟩

/-! ## The messages -/

section Messages

/-- **The masked table at the deployed prover** (`Claims.ZKMal.Masked.tabC`'s `coinedOf`, at one table). -/
noncomputable abbrev tabZk (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) : CoinedSetup :=
  coinedOf Claims.ZKMal.Masked.PE Tz t

variable (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) (cz : CoinsZK (tabZk Tz t).Rest)


/-- Rep `r`'s pads leaf at tree position `q` of a cut (`Claims.ZKMal.Masked.padLeafCut` at one table). -/
noncomputable def padLeafC (cut : ((tabZk Tz t).T cz).tab.Cut) (r : Fin 2) (q : ℕ) : ByteArray :=
  if hq : q < (tabZk Tz t).z.nQ + (tabZk Tz t).z.nPU then
    match (((tabZk Tz t).T cz).sP r).symm ⟨q, hq⟩ with
    | .inl a => (cut.leavesP r).1 a
    | .inr u => (cut.leavesP r).2 u
  else ByteArray.empty

/-- Level 0's leaf at tree position `q` of a cut (`Claims.ZKMal.Masked.leafAt` at one table). -/
noncomputable def leafAtC (cut : ((tabZk Tz t).T cz).tab.Cut) (q : ℕ) : ByteArray :=
  if hq : q < (tabZk Tz t).z.nS + (tabZk Tz t).z.nU then
    match ((tabZk Tz t).T cz).s0.symm ⟨q, hq⟩ with
    | .inl a => cut.leaves0.1 a
    | .inr u => cut.leaves0.2 u
  else ByteArray.empty

/-- **What rep `r`'s messages read from a cut** (`Claims.ZKMal.Masked.repSrcCut` at one table, `repSrcCut_eq`). -/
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

/-- **What the table's messages read from a cut**: level 0's leaves by tree position and each rep's source
(`Claims.ZKMal.Masked.tabSrcCut` at one table); the default past it. -/
noncomputable def tabSrcCutC (cut : ((tabZk Tz t).T cz).tab.Cut) (i : ℕ) : FlockComplete.TabSrc :=
  if i = 0 then
    { leaf0 := leafAtC Tz t cz cut
      row0 := fun _ => #[]
      salt0 := fun _ => ByteArray.empty
      rep := fun r => if hr : r < 2 then repSrcC Tz t cz cut ⟨r, hr⟩ else default }
  else default

/-- A value of level 0's opened positions at tree position `q`, `d` elsewhere (`Claims.ZKMal.Masked.at0`). -/
noncomputable def at0C {α : Type} (d : α) (f : Fin (tabZk Tz t).z.nS → α) (q : ℕ) : α :=
  if hq : q < (tabZk Tz t).z.nS + (tabZk Tz t).z.nU then
    match ((tabZk Tz t).T cz).s0.symm ⟨q, hq⟩ with
    | .inl a => f a
    | .inr _ => d
  else d

/-- A value of rep `r`'s opened pads positions at tree position `q`, `d` elsewhere (`Claims.ZKMal.Masked.atP`). -/
noncomputable def atPC (r : Fin 2) {α : Type} (d : α) (f : Fin (tabZk Tz t).z.nQ → α) (q : ℕ) : α :=
  if hq : q < (tabZk Tz t).z.nQ + (tabZk Tz t).z.nPU then
    match (((tabZk Tz t).T cz).sP r).symm ⟨q, hq⟩ with
    | .inl a => f a
    | .inr _ => d
  else d

/-- **What the table's messages read from a view** (`Claims.ZKMal.Masked.tabSrcView` at one table): the view as a cut,
level 0's opened rows and salts, and each rep's `τ`, its salt and the pads' opened columns and salts by tree position. -/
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

/-- **The source of a table output**: a view's (`tabSrcViewC`), or a cut's (`tabSrcCutC`) where the prover stopped. -/
noncomputable def srcOf (o : ((tabZk Tz t).T cz).tab.View ⊕ ((tabZk Tz t).T cz).tab.Cut) : ℕ → FlockComplete.TabSrc :=
  match o with
  | .inl v => tabSrcViewC Tz t cz v
  | .inr cut => tabSrcCutC Tz t cz cut

end Messages

/-- **The masked session read from a source**, answered by Core's coins: `sessionCut` at the setting's session and the
one table `t`, every send `j` answered by Core's answer `j` (`asksCut` at `liveCoin`, past every round). -/
def sessZk (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) (src : ℕ → FlockComplete.TabSrc) : Session :=
  (FlockComplete.sessionCut (FlockComplete.asksCut (liveCoin s ω) (answerCounts s).length)
    Claims.ZKMal.Masked.hsE s.spec (FlockDeploy.tabsOf #[t]) (FlockComplete.MaskRank.masksOf #[t]) src).go #[]

/-- **Each position's message from the nonce and a session's run**: `honestReplyWith`'s, at a run fixed in advance
(`replyOf_msgsOfRun`). -/
def msgsOfRun (s : Setting) (nonce : ByteArray) (run : Session) (p : ℕ) : Option Message :=
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
  if p = 0 then some (ofBytes (FlockComplete.fitBytes 32 nonce))
  else if p = 2 then
    ((run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?).map ofBytes
  else if p = 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
  else if p < frames then run.2[1 + (p - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)
  else match run.1 with
    | .ok (_, proofs) =>
      (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table (p - frames)
        (proofs.getD (p - frames) .empty)).map List.ofFn
    | .error _ => none

/-- **`msgsOfRun` is the honest reply's layout**: at a session fixed in advance, `honestReplyWith` sends `msgsOfRun`. -/
theorem replyOf_msgsOfRun (s : Setting) (nonce : ByteArray) (run : Session) :
    replyOf (msgsOfRun s nonce run) = honestReplyWith (fun _ => run) s nonce := rfl

/-- **The concrete message reading** at Core's coins `c`, the nonce `n` and the table's output `o`: the honest reply's
layout (`msgsOfRun`) of the masked session answered by Core's coins on the source `o` gives (`sessZk`, `srcOf`). -/
noncomputable def msgsZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (n : Nonce)
    (o : ((tabZk Tz t).T (czZk s t Tz c)).tab.View ⊕ ((tabZk Tz t).T (czZk s t Tz c)).tab.Cut) : ℕ → Option Message :=
  msgsOfRun s ⟨Array.ofFn n⟩ (sessZk s t c.2 (srcOf Tz t (czZk s t Tz c) o))

/-! ## The refusal of an outer coin `1` -/

/-- **Repetition `q`'s zerocheck outer coins hold a `1`** in the answers `A`: element `i < m − 13` of its second round's
answer, `OuterOneZk`'s disjunct at `q` read off any answers. -/
def OuterIn (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (q : ℕ) : Prop :=
  ∃ i < t.m - 13, i < countAt s (repAt s q + 1) ∧ FlockComplete.coinOf (A (repAt s q + 1)) i = 1

/-- The position of repetition `q`'s second round's answer in Core's run (answer `j ≥ 1` at `4 + 2j`). -/
def outerPos (s : Setting) (q : ℕ) : ℕ := 4 + 2 * (repAt s q + 1)

/-- **The prover has stopped by position `p`**: a repetition's outer coins, answered before `p`, hold a `1`. -/
def StopsAt (s : Setting) (t : _root_.Flock.Stmt) (A : ℕ → Hash.Msg) (p : ℕ) : Prop :=
  ∃ q < 2, outerPos s q < p ∧ OuterIn s t A q

/-- `OuterOneZk` is `OuterIn` at Core's answers, at a repetition. -/
theorem outerOneZk_iff (s : Setting) (t : _root_.Flock.Stmt) (ω : Live s) :
    OuterOneZk s t ω ↔ ∃ q < 2, OuterIn s t (liveAnswers s ω) q := Iff.rfl

open Classical in
/-- **The honest masked prover that refuses an outer coin `1`**: `honestReplyZk`, sending nothing from the first
position after a repetition's second round answered with an outer coin `1` (`StopsAt`, read off the history). This is the
deployed prover's refusal (`zk_veil::Masking::refuse_outer`, the frame's `Masker.answer`): the pure session
`sessionSZk` does not refuse there, and goes on to the inner proof, whose batched constraint the honest pads miss by a
witness-dependent amount at such a coin. It differs from `honestReplyZk` only at coins in `OuterOneZk`, inside
`RefusedZk`. -/
noncomputable def honestReplyZkR (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.TapeZk) : Rounds.Reply Ask := fun p a xs =>
  if StopsAt s t (answers xs) p then .ok none else honestReplyZk H s t w ρ p a xs

open Classical in
/-- **The concrete message reading, refusing as the honest prover does**: `msgsZk`, nothing from the first position after
a repetition's second round whose answer at Core's coins holds an outer coin `1`. -/
noncomputable def msgsZkR (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) (c : Message × Live s) (n : Nonce)
    (o : ((tabZk Tz t).T (czZk s t Tz c)).tab.View ⊕ ((tabZk Tz t).T (czZk s t Tz c)).tab.Cut) (p : ℕ) :
    Option Message :=
  if StopsAt s t (liveAnswers s c.2) p then none else msgsZk s t Tz c n o p

/-- **The concrete reading** of the masked table model at Core's coins: the coins `czZk`, the messages `msgsZkR`. -/
noncomputable def readingZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : CoreReading (tabZk Tz t) s :=
  ⟨czZk s t Tz, msgsZkR s t Tz⟩


/-! ## The model's witness -/

/-- **The model's witness of a run's witness**: its packed table at the table's size (`Readable.zOf`, one table),
`Claims.ZKMal.Masked.wtOf` at one table. -/
noncomputable def witZk (Tz : TabZK 𝔽 mPts) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : Witness (tabZk Tz t).S.m :=
  _root_.Flock.Readable.zOf 1 w 0 (tabZk Tz t).S.m

/-- **A witness satisfying `t` gives a valid model witness**, at a masked table whose statement is `t`'s `stmtOf`. -/
theorem valid_witZk {Tz : TabZK 𝔽 mPts} {t : _root_.Flock.Stmt} {hwf : StmtWF t}
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) {w : Claims.Flock.Wit} (hw : Traced t w) :
    (tabZk Tz t).Valid (witZk Tz t w) := by
  obtain ⟨_, hsat⟩ := hw
  show Tz.S.Satisfies (_root_.Flock.Readable.zOf 1 w 0 Tz.S.m)
  rw [hS]
  exact hsat

/-- **The refinement's law at the concrete reading, open.** On every witness `w` satisfying `t` and at every Core coin
vector `c`, the law of the run of the refusing honest prover `honestReplyZkR` over the window `windowZk` is Core's run
against a uniform nonce and the honest table output (`outExe`) at `czZk s t Tz c` on `witZk Tz t w`, read by
`msgsZkR s t Tz`. `Masked/Law.lean` reduces it to the deterministic `PointZk` (`lawZk_of_point`).

Why it is open: it is the refinement of the deployed masked session to the table model at Core's run. At the deployed
coin vectors it is what `Claims.ZKMal.Masked` states as `PrefixLive`, `SimCommit`, `SimPiop`, `SimLig`, `SimInner`,
`SimSession`, `CausalExe` and `FinExe` (`Claims/ZK/Split.lean`: the session read from the cut sends the session's
bodies, the last message is `Final.encode` of the view's run), each proved on its own there; here it further needs
that the honest tape window's uniform law (`windowZk`: the nonce and one executable cell) is pushed by `exeTape` onto
the model's `Rand × salts` with the nonce beside it, and the step from the deployed coin vectors to Core's answers
(`liveCoin_toLive`) through the honest reply's layout (`replyOf_msgsOfRun`). -/
def LawZk (s : Setting) (t : _root_.Flock.Stmt) (Tz : TabZK 𝔽 mPts) : Prop :=
  ∀ w, Traced t w → ∀ c : Message × Live s,
    (PMF.uniformOfFintype windowZk.Tp).map (fun x => viewZk s (honestReplyZkR sha512 s t w (windowZk.tape x)) c.1 c.2) =
      (PMF.uniformOfFintype (Nonce × (((tabZk Tz t).T (czZk s t Tz c)).tab.Rand ×
          (((tabZk Tz t).T (czZk s t Tz c)).tab.Hid → ZkView.Salt)))).map fun p =>
        viewZk s (replyOf (msgsZkR s t Tz c p.1 (outExe (tabZk Tz t) (czZk s t Tz c) (witZk Tz t w) p.2.1 p.2.2)))
          c.1 c.2

/-- `Realizes` at the concrete reading and witness: its validity by proof (`valid_witZk`), its law `LawZk`. -/
theorem realizes_of_law {s : Setting} {Tz : TabZK 𝔽 mPts} {t : _root_.Flock.Stmt} {hwf : StmtWF t}
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) (hL : LawZk s t Tz) :
    Realizes (readingZk s t Tz) t windowZk (fun w ρ => honestReplyZkR sha512 s t w ρ) (witZk Tz t) :=
  ⟨fun _ hw => valid_witZk hS hw, hL⟩

/-! ## At a fitted masked session -/

/-- **The model's region values are public at a fitted masked session's table** (`PublicRegions` at the deployed prover):
masked setup's statement is `Stmt.setupHidden`'s (`masked_setupHidden`), so it is well formed with well-formed
regions (`HiddenExec.setupHidden_wf`) of whole words (`setupHidden_whole`), and `coinedOf_reg` gives it at the masked
table whose statement is its `stmtOf` (`maskedTable_of_setup`). -/
theorem publicRegions_of_setup {p : Plain.Profile} {sample : Lean.Json} {spec : _root_.Flock.SessionSpec}
    {t : _root_.Flock.Stmt} {mPts : ℕ} (hT : PlainTags p.files.tags) (hc : p.files.count ≤ 1)
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (Tz : TabZK 𝔽 mPts) (hwf : StmtWF t)
    (hS : Tz.S = stmtOf t hwf (regionsOf t)) : PublicRegions Claims.ZKMal.Masked.PE Tz t := by
  obtain ⟨hst, -, -⟩ := masked_setupHidden hT hc hs
  obtain ⟨-, hr⟩ := HiddenExec.setupHidden_wf hst
  exact coinedOf_reg Claims.ZKMal.Masked.PE Tz t hwf hr hS (setupHidden_whole hst)

/-- **SHVZK of the masked argument at Core's run, for a fitted masked session, at the concrete reading, at any hm96
hiding gap.** For a setting `Masked.fitted` builds, at the plain profile's tag class and one table, with `t` the
statement `Masked.setup` returns: there is the masked table `Tz` of `t` (the deployed `y.table` of
`maskedTable_of_setup`) such that, where the concrete reading's law holds (`LawZk s t Tz`, open), Core's run of
`Masked.protocol s` against `honestReplyZkR sha512 s t` is `Verity.Security.SHVZK` within `2·nPreZk t·δ` for the one
simulator `simZk (readingZk s t Tz) w0`, at every dummy witness `w0` and every `δ` at which hm96 hides. The simulator
reads the setting, the statement, Core's coins, its own uniform nonce and `w0`, and no witness. The model's witness is
valid (`valid_witZk`) and its region values public (`publicRegions_of_setup`) by proof. -/
theorem shvzk_masked_fitted_at {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, LawZk s t Tz → ∀ {δ : ℝ≥0∞}, Claims.Hm96Hiding ZkView.My ZkView.saltHash δ →
        ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (2 * (nPreZk t : ℝ≥0∞) * δ)) := by
  obtain ⟨t, hs⟩ := setup_of_fitted h
  obtain ⟨-, -, y, hy, hM, -, hwf, hS⟩ := maskedTable_of_setup (n := 0) hT hc hs
  refine ⟨t, hs, y.table, fun hL δ hT1 w0 => ?_⟩
  obtain ⟨-, -, -, -, ⟨c⟩, hC⟩ := coinedOf_setup_of Claims.ZKMal.Masked.PE y.table t hwf hS hM.1 hM.2
  have hz := y.hz
  rw [hy] at hz
  have hcard := card_leafPos_eq Claims.ZKMal.Masked.PE y.table t hz rfl
    (CoinsZK.mk (fun _ => default) (fun _ => default) c)
  have := shvzk_of_reading_at hC (readingZk s t y.table) t windowZk _ (witZk y.table t) (realizes_of_law hS hL)
    (publicRegions_of_setup hT hc hs y.table hwf hS) hT1 w0
  rw [hcard] at this
  exact this

/-- **`shvzk_masked_fitted_at` at the pinned key's gap**: within `εZk t = 2·nPreZk t·δ₁`, with no hypothesis on the key
(`hm96Hiding_gap`). -/
theorem shvzk_masked_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, LawZk s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose (εZk t)) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_at h hT hc
  exact ⟨t, hs, Tz, fun hL w0 => hK hL (FlockSoundness.CROnly.hm96Hiding_gap ZkView.My ZkView.saltHash) w0⟩

/-- **The error at the deployed premise `hash-derived-key`** (`Assumptions.Zk.HashDerivedKeyHm96`: hm96 hides at
`2^-193` at the pinned key): `2·nPreZk t·2^-193 ≤ 2^-128` where the table has at most `2^64` pre-final leaves. That
premise is `PinnedGapSmall` read through hiding rather than the gap. -/
theorem εKey_le {t : _root_.Flock.Stmt} (hn : nPreZk t ≤ 2 ^ 64) :
    2 * (nPreZk t : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) ≤ (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
  have hn' : (nPreZk t : ℝ≥0∞) ≤ (2 : ℝ≥0∞) ^ (64 : ℕ) := by exact_mod_cast hn
  calc 2 * (nPreZk t : ℝ≥0∞) * (2 : ℝ≥0∞) ^ (-193 : ℤ) ≤ 2 * (2 : ℝ≥0∞) ^ (64 : ℕ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by
        gcongr
    _ = (2 : ℝ≥0∞) ^ ((65 : ℕ) : ℤ) * (2 : ℝ≥0∞) ^ (-193 : ℤ) := by rw [zpow_natCast]; ring
    _ = (2 : ℝ≥0∞) ^ (-128 : ℤ) := by
        rw [← ENNReal.zpow_add (by norm_num) (by norm_num)]
        norm_num

/-- **A fitted masked session's table has at most `2^64` pre-final leaves** (`nPreZk_le`): its `m` is in `[25, 35]`
(`plan_of_setting`) and its `k_log ≤ m` (`StmtWF`, `maskedTable_of_setup`). -/
theorem nPreZk_le_of_fitted {p : Plain.Profile} {sample : Lean.Json} {s : Setting} {t : _root_.Flock.Stmt}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hs : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) :
    nPreZk t ≤ 2 ^ 64 := by
  have hset : ∃ b, Verity.Flock.Masked.setting p sample b = .ok s := by
    unfold Verity.Flock.Masked.fitted fittedWith at h
    obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
    dsimp only at h
    split at h
    case isFalse => cases h
    exact ⟨_, h⟩
  obtain ⟨b, hset⟩ := hset
  obtain ⟨-, -, -, h1, h2, -⟩ := plan_of_setting hset hs
  obtain ⟨-, -, -, -, -, -, hwf, -⟩ := maskedTable_of_setup (n := 0) hT hc hs
  exact nPreZk_le h1 h2 hwf.hk

/-- **SHVZK of the masked argument within `2^-128` under `hash-derived-key`**: `shvzk_masked_fitted_at` at
`δ = 2^-193`, conditional on `LawZk` and the deployed premise `Assumptions.Zk.HashDerivedKeyHm96`; the table's at most
`2^64` pre-final leaves are proved (`nPreZk_le_of_fitted`). -/
theorem shvzk_masked_fitted_key (hKey : FlockSoundness.Assumptions.Zk.HashDerivedKeyHm96) {p : Plain.Profile}
    {sample : Lean.Json} {s : Setting} (h : Verity.Flock.Masked.fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ Tz : TabZK 𝔽 s.spec.mPts, LawZk s t Tz → ∀ w0 : Witness (tabZk Tz t).S.m,
        Security.SHVZK (Dist := PMF) (fun (_ : Unit) w => Traced t w)
          (fun _ w x => honestReplyZkR sha512 s t w (windowZk.tape x)) (fun c : Message × Live s => c)
          (fun prover c _ => viewZk s prover c.1 c.2) (PMF.uniformOfFintype windowZk.Tp)
          (· = simZk (readingZk s t Tz) w0) (StatClose ((2 : ℝ≥0∞) ^ (-128 : ℤ))) := by
  obtain ⟨t, hs, Tz, hK⟩ := shvzk_masked_fitted_at h hT hc
  refine ⟨t, hs, Tz, fun hL w0 => ?_⟩
  intro u
  obtain ⟨S, hS, hcl⟩ := hK hL hKey w0 u
  exact ⟨S, hS, fun c w hw => (hcl c w hw).mono (εKey_le (nPreZk_le_of_fitted h hT hc hs))⟩


/-! ## The reading's rounds against the masked plan -/

/-- **`czZk`'s rounds are the masked plan's** (`plan_of_setting`, `countAt_rep`): at a setting `Masked.setting` builds,
a repetition's replay round `k` draws `replayCoins`'s `k`-th count, and its round `ligOff s t f` (`czZk`'s Ligerito and
inner-proof reads) draws `tailCoins sch`'s `f sch`-th, `sch` the statement's `--zk` schedule. -/
theorem czZk_rounds {p : Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting} {t : _root_.Flock.Stmt}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (ht : Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t)) (hk : 6 ≤ t.c.kLog) :
    ∃ sch tPad, _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad) ∧ ∀ q < 2,
      (∀ k < (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).size,
        countAt s (repAt s q + k) = (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList.getD k 0) ∧
      ∀ f : _root_.Flock.Schedule → ℕ, f sch < (tailCoins sch).size →
        countAt s (repAt s q + ligOff s t f) = (tailCoins sch).toList.getD (f sch) 0 := by
  obtain ⟨sch, tPad, hz, hm, -, hplan, -, -⟩ := plan_of_setting h ht
  have hR : (_root_.Flock.ZkServer.Session.replayCoins t.m t.c.kLog).toList.length = t.m + t.c.kLog - 6 := by
    rw [replayCoins_toList]; simp; omega
  refine ⟨sch, tPad, hz, fun q hq => ⟨fun k hk' => ?_, fun f hf => ?_⟩⟩
  · have hk'' : k < s.schedule.plan.length := by
      rw [hplan, planZk, List.length_append, Array.length_toList]; omega
    rw [countAt_rep hq hk'', hplan, planZk, List.getD_append _ _ _ _ (by rw [Array.length_toList]; exact hk')]
  · have e : ligOff s t f = (t.m + t.c.kLog - 6) + (2 + s.spec.points * t.regions.size + 1) + f sch := by
      unfold ligOff FlockComplete.piopRoundsZk
      rw [hz]
    have hlen : ligOff s t f < s.schedule.plan.length := by
      rw [e, hplan, planZk, List.length_append, hR]
      simp only [List.length_append, List.length_replicate, List.length_cons, Array.length_toList]
      omega
    rw [countAt_rep hq hlen, hplan, planZk, e, List.getD_append_right _ _ _ _ (by omega), hR,
      show t.m + t.c.kLog - 6 + (2 + s.spec.points * t.regions.size + 1) + f sch - (t.m + t.c.kLog - 6) =
        (2 + s.spec.points * t.regions.size) + (1 + f sch) by omega,
      List.getD_append_right _ _ _ _ (by simp), List.length_replicate, Nat.add_sub_cancel_left]
    simp [Nat.add_comm 1]

end FlockArgument.Masked
