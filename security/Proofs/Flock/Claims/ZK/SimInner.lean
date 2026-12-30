module

public import Proofs.Flock.Claims.ZK.Split
public import Proofs.Flock.Claims.Complete.Zk.InnerGo
import Flock.With.SimWalk
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init
import Proofs.Flock.Claims.Complete.Json.Goals
import Proofs.Flock.Claims.Complete.Zk.RingSwitch
import Proofs.Flock.Claims.DeployK
import Proofs.Flock.Soundness.Discharge.ZkExec.RunsSeams

/-!
# Hybrid 2 against hybrid 3: a rep's inner proof from the cut (`SimInner`)

`repMix 2` and `repMix 3` share every phase up to the inner proof (`innerPre`, `repMix_eq`). There `repMix 2` runs
`innerCut` on the cut's source and `repMix 3` the session's `innerP` on the honest pads. Both absorb the label and
`final_c`, then send four rounds, `ε`, the batching coins, `β` and the query coins, each answered by `asksCut`
(`squeezeCut_go`, `sampleCut_go`): the send is recorded, then refused at or past round `n`, else answered by its
round's coin.

* **`innerCut_alike`**: where the source carries what the session absorbs at each round the session reaches
  (`InnerSrc`), the two inner proofs send the same bodies, leave the same transcript and agree up to `eraseIP`.
  `InnerSrc` asks for:
  - the triple's openings `ρ`, `σ` once `ε` is answered;
  - the batched constraint at the honest pads, and `τ`'s commitment, once the batching coins are;
  - `Y` once `β` is, where `β ≠ 0`.
* **`simInner_of`**: `SimInner` from `InnerSrcE`, the deployed instance of `InnerSrc` at the cut's source, wherever the
  shared phases reach the inner proof.
* **`innerPre_slot`**: where they do, the inner proof begins at `repSlot … (innerOff 0)`, the round the cut reads `ε`
  at: `innerPre_size` counts the shared phases' sends at `asksCut` through the exact counts at `asksS` (`okS`).
* **`innerSrcE_triple`**: `InnerSrcE`'s `triple` there: the cut's `inner r` is the session's `ρ_in`, `σ_in` at the
  honest pads (`innerTripleE`).
* **`innerYE`**: wherever the cut sent `Y₁`, its `Y` read in `yAt`'s order is the session's `h ‖ pad_h + β·(μ ‖ pad_μ)`
  at the honest pads, `β` the coin two rounds after `ε`'s.
-/

@[expose] public section

namespace FlockComplete.SimInner

open Flock Transcript Replay

/-! ## Steps in the pure session -/

/-- A bind whose first step both sides share: the continuations need only agree where that step returns. -/
theorem go_bind_congr_r {α β : Type} {x : TMW PS α} {f g : α → TMW PS β} {t : Transcript} {l : Array Hash.Msg}
    (h : ∀ a t' l', (x.run t).go l = (.ok (a, t'), l') → ((f a).run t').go l' = ((g a).run t').go l') :
    ((x >>= f).run t).go l = ((x >>= g).run t).go l := by
  rw [StateT.run_bind, StateT.run_bind, go_bind, go_bind]
  match hx : (x.run t).go l with
  | (.ok (a, t'), l') => exact h a t' l' hx
  | (.error e, l') => rfl

theorem ite_ok {α τ σ : Type} {c : Prop} [Decidable c] {e : String} {v a : α} {T T' : τ} {L L' : σ}
    (h : ((if c then .error e else .ok (v, T) : Except String (α × τ)), L) = (.ok (a, T'), L')) :
    ¬ c ∧ v = a ∧ T = T' ∧ L = L' := by
  by_cases hc : c
  · simp [hc] at h
  · simp only [hc, ↓reduceIte, Prod.mk.injEq, Except.ok.injEq] at h
    exact ⟨hc, h.1.1, h.1.2, h.2⟩

theorem liftTM_ok_log {α : Type} {x : TM α} {t t' : Transcript} {a : α} {l l' : Array Hash.Msg}
    (h : ((liftTM x : TMW PS α).run t).go l = (.ok (a, t'), l')) : l = l' := by
  rw [liftTM_go] at h
  exact (Prod.mk.inj h).2

/-- **A send answered by `asksCut`**: recorded, then refused at or past round `n`, else answered by round `l.size`'s
coin. -/
theorem cutRound_go (coin : ℕ → ℕ → F128) (n : ℕ) (c : ByteArray) (l : Array Hash.Msg) :
    ((asksCut coin n).round c).go l =
      (if n ≤ l.size then .error "past the openings" else .ok (coin l.size), l.push (Claims.toMsg c)) := by
  have e : ((asksCut coin n).round c).go l =
      (if n ≤ l.size then (throw "past the openings" : PS (ℕ → F128)) else pure (coin l.size)).go
        (l.push (Claims.toMsg c)) := rfl
  rw [e]
  by_cases hn : n ≤ l.size <;> simp only [hn, ↓reduceIte] <;> rfl

theorem squeezeCut_go (coin : ℕ → ℕ → F128) (n : ℕ) (kind : UInt8) {m : ℕ} (hm : m ≠ 0) (t : Transcript)
    (l : Array Hash.Msg) :
    ((squeezeP (asksCut coin n) kind m).run t).go l =
      (if n ≤ l.size then .error "past the openings"
        else .ok ((Array.range m).map (coin l.size), afterSq t kind m (coin l.size)),
        l.push (Claims.toMsg (framed t kind m))) := by
  simp only [squeezeP, StateT.run, hm, ite_false]
  rw [go_bind, cutRound_go]
  by_cases hn : n ≤ l.size
  · simp only [hn, ↓reduceIte]
  · simp only [hn, ↓reduceIte]
    rfl

theorem sampleVecCut_go (coin : ℕ → ℕ → F128) (n : ℕ) {m : ℕ} (hm : m ≠ 0) (t : Transcript)
    (l : Array Hash.Msg) :
    ((sampleVecP (asksCut coin n) m).run t).go l =
      (if n ≤ l.size then .error "past the openings"
        else .ok ((Array.range m).map (coin l.size), afterSq t 2 m (coin l.size)),
        l.push (Claims.toMsg (framed t 2 m))) :=
  squeezeCut_go coin n 2 hm t l

theorem sampleCut_go (coin : ℕ → ℕ → F128) (n : ℕ) (t : Transcript) (l : Array Hash.Msg) :
    ((sampleP (asksCut coin n)).run t).go l =
      (if n ≤ l.size then .error "past the openings" else .ok (coin l.size 0, afterSq t 1 1 (coin l.size)),
        l.push (Claims.toMsg (framed t 1 1))) := by
  by_cases hn : n ≤ l.size
  · unfold sampleP
    rw [StateT.run_bind, go_bind, squeezeCut_go coin n 1 one_ne_zero]
    simp only [hn, ↓reduceIte]
  · have h1 := squeezeCut_go coin n 1 one_ne_zero t l
    simp only [hn, ↓reduceIte] at h1
    unfold sampleP
    rw [bind_go h1]
    simp only [hn, ↓reduceIte]
    show (Except.ok (_, _), _) = _
    simp

/-! ## The inner proof from the source against the session's -/

/-- The inner proof's coins at `asksCut`'s rounds `L` to `L + 3`. -/
def cutCoins (coin : ℕ → ℕ → F128) (L : ℕ) : InZ.Challenges := ⟨coin L, coin (L + 1), coin (L + 2), coin (L + 3)⟩

/-- **What the source carries for an inner proof begun after `L` bodies**, against the honest pads `p` and the
constraints `cons`, at the coins `asksCut coin n` answers (round `k < n`). Each holds where its round is answered:
* the triple's openings `ρ`, `σ` once `ε` (round `L`) is;
* once the batching coins (round `L + 1`) are, the batched constraint at the pads, and `τ`'s commitment through `h`;
* `Y` once `β` (round `L + 2`) is, and is not `0`. -/
structure InnerSrc (coin : ℕ → ℕ → F128) (n : ℕ) (h : ByteArray → ByteArray) (lay : Zk.PadLayout) (p : PadsZk)
    (cons : Array (String × Zk.Lin)) (src : RepSrc) (L : ℕ) : Prop where
  triple : L < n → src.rhoIn = InZ.rho lay p (cutCoins coin L) ∧ src.sigmaIn = InZ.sigma lay p
  batched : L + 1 < n →
    ((InZ.lin lay p cons (cutCoins coin L)).c + dot (InZ.lin lay p cons (cutCoins coin L)).a p.h).isZero = true
  tauCom : L + 1 < n → src.tauCom = InZ.tcOf h (InZ.tau lay p cons (cutCoins coin L)) p.tauSalt
  y : L + 2 < n → (coin (L + 2) 0).isZero = false → src.y = InZ.y p (cutCoins coin L)

/-- **The inner proof from the source sends what the session's sends**: at `asksCut`, where the source carries the
session's values (`InnerSrc`), `innerCut` and `innerP` send the same bodies, leave the same transcript, and return inner
proofs equal up to `eraseIP`, so any continuation that reads its inner proof through `eraseIP` agrees. -/
theorem innerCut_alike {β : Type} {coin : ℕ → ℕ → F128} {n : ℕ} {h : ByteArray → ByteArray} {lay : Zk.PadLayout}
    {p : PadsZk} {ic : InnerCommit} {finalC : F128} {src : RepSrc} {cons : Array (String × Zk.Lin)}
    {f : Zk.InnerProof → TMW PS β} (hf : ∀ i i', eraseIP i = eraseIP i' → f i = f i') {t : Transcript}
    {l : Array Hash.Msg} (hsrc : InnerSrc coin n h lay p cons src l.size) :
    ((innerCut (asksCut coin n) lay ic finalC src cons >>= f).run t).go l =
      ((innerP (asksCut coin n) (Hashes.ofSha512 h) lay p ic finalC cons >>= f).run t).go l := by
  obtain ⟨hrs, hbat, htc, hy⟩ := hsrc
  unfold innerCut innerP
  simp only [bind_assoc]
  refine go_bind_congr_r fun _ t₁ l₁ h₁ => ?_
  obtain rfl := liftTM_ok_log h₁
  refine go_bind_congr_r fun _ t₂ l₂ h₂ => ?_
  obtain rfl := liftTM_ok_log h₂
  refine go_bind_congr_r fun eps t₃ l₃ h₃ => ?_
  obtain ⟨hn₀, rfl, rfl, rfl⟩ := ite_ok ((sampleCut_go coin n t₂ l).symm.trans h₃)
  obtain ⟨hρ, hσ⟩ := hrs (by omega)
  simp only [InZ.rho, InZ.sigma, cutCoins] at hρ hσ
  rw [hρ, hσ]
  refine go_bind_congr_r fun _ t₄ l₄ h₄ => ?_
  obtain rfl := liftTM_ok_log h₄
  refine go_bind_congr_r fun gs t₅ l₅ h₅ => ?_
  obtain ⟨hn₁, rfl, rfl, rfl⟩ := ite_ok ((sampleVecCut_go coin n (by simp [Zk.triple]) t₄ _).symm.trans h₅)
  simp only [Array.size_push] at hn₁ ⊢
  have hz := hbat (by omega)
  have hτ := htc (by omega)
  simp only [InZ.lin, InZ.all, InZ.tau, InZ.rho, InZ.sigma, cutCoins] at hz hτ
  simp only [hz, Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind_assoc]
  rw [tauCommitmentWith_ofSha512]
  rw [bind_go (x := StateT.lift (pure _)) rfl]
  rw [hτ]
  refine go_bind_congr_r fun _ t₆ l₆ h₆ => ?_
  obtain rfl := liftTM_ok_log h₆
  refine go_bind_congr_r fun beta t₇ l₇ h₇ => ?_
  obtain ⟨hn₂, rfl, rfl, rfl⟩ := ite_ok ((sampleCut_go coin n t₆ _).symm.trans h₇)
  simp only [Array.size_push, Nat.add_assoc, Nat.reduceAdd] at hn₂ ⊢
  by_cases hb : (coin (l.size + 2) 0).isZero = true
  · simp only [hb, ↓reduceIte, bind_assoc]
    rfl
  · have hY := hy (by omega) (by simpa using hb)
    simp only [InZ.y, cutCoins] at hY
    simp only [hb, Bool.false_eq_true, ↓reduceIte, bind_assoc]
    rw [hY]
    refine go_bind_congr_r fun _ t₈ l₈ h₈ => ?_
    obtain rfl := liftTM_ok_log h₈
    refine go_bind_congr_r fun _ t₉ l₉ _ => ?_
    simp only [pure_bind]
    exact congrArg (fun z : TMW PS β => (z.run t₉).go l₉) (hf _ _ rfl)

/-! ## The phases hybrids 2 and 3 share -/

/-- **The phases `repMix k` shares for every `k ≥ 2`**, up to its inner proof: the session's PIOP and Ligerito
(level 0's opening erased), the replay and the constraints. Returns `final_c`, the proof, level 0's messages and the
constraints. -/
def innerPre (io : Asks PS) (hs : Hashes PS) (st : Setup) (sch : Schedule) (tPad rep : Nat) (dom : ByteArray)
    (tr : Trace) (t : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk) (ic : InnerCommit)
    (extra lanePad : Nat → Nat → F128) (salt : Nat → Nat → ByteArray) (nonce : Nat → Nat → UInt64)
    (prior : Array (List F128)) (words : List Nat) :
    TMW PS (F128 × Proof × Zk.Level0Msgs × Array (String × Zk.Lin)) := do
  let lay := Zk.PadLayout.new st.m st.kLog sch.k0
  let (zp, lp, ss, T, sws) ← piopPZk io st lay pads.h tr (flat cm0.cap) ic.root extras prior words
  let (lg, zl, rec) ← do
      let (lg, zl, rec) ← ligeritoPZk io hs st.merkle sch T cm0 t (basisVals sws (st.m - 7)) lay pads.h rep tPad extra
        lanePad salt nonce
      pure (eraseL lg, zl, rec)
  let p : Proof := { cap := cm0.cap, params := pcsParams st.merkle sch, zerocheck := zp, lincheck := lp,
                     ringSwitches := ss, ligerito := lg }
  let tr' ← get
  let (rp, _) ← StateT.lift (monadLift ((Zk.replay st lay p ic.root).run (Transcript.init tr'.rounds dom)) :
    PS (Zk.Replayed × Transcript))
  let ccAb := Zk.claimCheck rp.claims[0]! ss[0]!
  let ccC := Zk.claimCheck rp.claims[1]! ss[1]!
  let lgc ← StateT.lift (monadLift (Zk.ligeritoConstraints lay rec lg zl) : PS (Array (String × Zk.Lin)))
  return (zp.finalC, p, zl,
    rp.cons ++ #[("ring switch ab", rp.abValue.addConst ccAb), ("ring switch c", rp.cValue.addConst ccC)] ++ lgc)

/-- **`repMix k` for `k ≥ 2`**: the shared phases (`innerPre`), then the inner proof, from the source at `k = 2` and the
session's at `k ≥ 3`. -/
theorem repMix_eq (k : ℕ) (hk : 2 ≤ k) (io : Asks PS) (hs : Hashes PS) (st : Setup) (sch : Schedule) (tPad rep : Nat)
    (dom : ByteArray) (tr : Trace) (t : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk)
    (ic : InnerCommit) (extra lanePad : Nat → Nat → F128) (salt : Nat → Nat → ByteArray)
    (nonce : Nat → Nat → UInt64) (prior : Array (List F128)) (words : List Nat) (src : RepSrc) :
    repMix k io hs st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce prior words src =
      innerPre io hs st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce prior words >>= fun o =>
        (if k ≤ 2 then innerCut io (Zk.PadLayout.new st.m st.kLog sch.k0) ic o.1 src o.2.2.2
          else innerP io hs (Zk.PadLayout.new st.m st.kLog sch.k0) pads ic o.1 o.2.2.2) >>= fun inner =>
        pure (eraseZ { proof := o.2.1, level0 := o.2.2.1, inner }) := by
  unfold repMix innerPre
  simp only [show k ≠ 0 by omega, show ¬ k ≤ 1 by omega, ↓reduceIte, bind_assoc]
  refine bind_congr fun ⟨zp, lp, ss, T, sws⟩ => ?_
  simp only [pure_bind]
  refine bind_congr fun ⟨lg, zl, rec⟩ => ?_
  dsimp only
  refine bind_congr fun tr' => ?_
  refine bind_congr fun ⟨rp, _⟩ => ?_
  refine bind_congr fun lgc => ?_
  by_cases hk2 : k ≤ 2 <;> simp only [hk2, ↓reduceIte]

/-! ## How many bodies the shared phases send

`asksCut` answers what `asksS` would where it answers at all, so an ok run at `asksCut` is the same run at `asksS` on
responses that carry the cut's coins (`okS`), and the exact counts of `Exact` carry over. -/

section Slots

open With

/-- **Where the left run returns, the right returns the same**, with the same log. -/
def okS : With.Sim PS PS where
  R x y := ∀ l a l', x.go l = (.ok a, l') → y.go l = (.ok a, l')
  pure _ _ _ _ h := h
  bind {α β x y f g} hxy hfg l b l'' h := by
    obtain ⟨a, l', h1, h2⟩ := JsonRT.go_bind_ok h
    rw [go_bind, hxy _ _ _ h1]
    exact hfg a _ _ _ h2
  throw _ _ _ _ h := by cases h
  lift _ _ _ _ h := h

theorem okS_refl {α : Type} (x : PS α) : okS.R x x := fun _ _ _ h => h

theorem okS_refl_st {α σ : Type} (x : StateT σ PS α) : (okS.st σ).R x x := fun _ => okS_refl _

theorem okS_refl_st2 {α σ τ : Type} (x : StateT τ (StateT σ PS) α) : ((okS.st σ).st τ).R x x :=
  fun _ => okS_refl_st _

theorem liftT_ok {α : Type} {x y : TMW PS α} (h : (okS.st Transcript).R x y) :
    ((okS.st Transcript).st LigState).R (liftT x) (liftT y) :=
  Sim.lift_st _ h

variable (coin : ℕ → ℕ → F128) (n : ℕ) (resp : ℕ → Hash.Msg) (hc : ∀ k, coinOf (resp k) = coin k)
include hc

/-- A round `asksCut` answers, `asksS` answers alike. -/
theorem okS_round (c : ByteArray) : okS.R ((asksCut coin n).round c) ((asksS resp).round c) := by
  intro l a l' h
  have e0 : ((asksCut coin n).round c).go l =
      (if n ≤ l.size then (throw "past the openings" : PS (ℕ → F128)) else pure (coin l.size)).go
        (l.push (Claims.toMsg c)) := rfl
  rw [e0] at h
  by_cases hn : n ≤ l.size
  · rw [ite_eq_left hn] at h
    cases h
  · rw [ite_eq_right hn] at h
    change (Except.ok (coin l.size), l.push (Claims.toMsg c)) = _ at h
    obtain ⟨⟨⟩, rfl⟩ := Prod.mk.inj h
    show (Except.ok (coinOf (resp l.size)), l.push (Claims.toMsg c)) = _
    rw [hc]

theorem squeezeP_ok (kind : UInt8) (m : ℕ) :
    (okS.st Transcript).R (squeezeP (asksCut coin n) kind m) (squeezeP (asksS resp) kind m) := by
  intro t
  unfold squeezeP
  sim_walk [okS_round coin n resp hc]

theorem sampleP_ok : (okS.st Transcript).R (sampleP (asksCut coin n)) (sampleP (asksS resp)) := by
  unfold sampleP
  sim_walk [squeezeP_ok coin n resp hc]

theorem sampleKP_ok : (okS.st Transcript).R (sampleKP (asksCut coin n)) (sampleKP (asksS resp)) := by
  unfold sampleKP
  sim_walk [squeezeP_ok coin n resp hc]

theorem zerocheckPZk_ok (m : ℕ) (digest cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace) :
    (okS.st Transcript).R (zerocheckPZk (asksCut coin n) m digest cap root lay h tr)
      (zerocheckPZk (asksS resp) m digest cap root lay h tr) := by
  unfold zerocheckPZk sampleVecP
  sim_walk [squeezeP_ok coin n resp hc, sampleP_ok coin n resp hc, okS_refl_st]

theorem lincheckPZk_ok (c : CircuitFold) (m : ℕ) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace) (zc : ZcOut) :
    (okS.st Transcript).R (lincheckPZk (asksCut coin n) c m lay h tr zc)
      (lincheckPZk (asksS resp) c m lay h tr zc) := by
  unfold lincheckPZk
  sim_walk [sampleP_ok coin n resp hc, okS_refl_st]

theorem ringSwitchP_ok (tr : Trace) (claims : Array Claim) :
    (okS.st Transcript).R (ringSwitchP (asksCut coin n) tr claims) (ringSwitchP (asksS resp) tr claims) := by
  unfold ringSwitchP sampleVecP
  sim_walk [squeezeP_ok coin n resp hc, okS_refl_st]

theorem piopPZk_ok (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace) (cap root : ByteArray)
    (extras : Array Claim) (prior : Array (List F128)) (words : List ℕ) :
    (okS.st Transcript).R (piopPZk (asksCut coin n) st lay h tr cap root extras prior words)
      (piopPZk (asksS resp) st lay h tr cap root extras prior words) := by
  unfold piopPZk
  sim_walk [zerocheckPZk_ok coin n resp hc, lincheckPZk_ok coin n resp hc, ringSwitchP_ok coin n resp hc, okS_refl_st]

theorem challengeP_ok (split : Bool) :
    ((okS.st Transcript).st LigState).R (challengeP (asksCut coin n) split) (challengeP (asksS resp) split) := by
  unfold challengeP
  sim_walk [liftT_ok, sampleKP_ok coin n resp hc, okS_refl_st2]

theorem oodIntroP_ok (nonce : ℕ → ℕ → UInt64) (g : Array F128) (dim : ℕ) :
    ((okS.st Transcript).st LigState).R (oodIntroP (asksCut coin n) nonce g dim)
      (oodIntroP (asksS resp) nonce g dim) := by
  unfold oodIntroP sampleVecP
  sim_walk [liftT_ok, squeezeP_ok coin n resp hc, sampleP_ok coin n resp hc, okS_refl_st2]

theorem queryP_ok (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme) (lv : Level) (cm : Commit) :
    ((okS.st Transcript).st LigState).R (queryP (asksCut coin n) nonce ms lv cm)
      (queryP (asksS resp) nonce ms lv cm) := by
  unfold queryP sampleVecP
  sim_walk [liftT_ok, squeezeP_ok coin n resp hc, okS_refl_st2]

theorem ligeritoPZk_ok (hs : Hashes PS) (ms : MerkleScheme) (sch : Schedule) (T : F128) (cm0 : Commit)
    (t b : Array F128) (lay : Zk.PadLayout) (h : Array F128) (rep tPad : ℕ) (extra lanePad : ℕ → ℕ → F128)
    (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64) :
    (okS.st Transcript).R (ligeritoPZk (asksCut coin n) hs ms sch T cm0 t b lay h rep tPad extra lanePad salt nonce)
      (ligeritoPZk (asksS resp) hs ms sch T cm0 t b lay h rep tPad extra lanePad salt nonce) := by
  unfold ligeritoPZk sampleVecP
  sim_walk [liftT_ok, squeezeP_ok coin n resp hc, sampleP_ok coin n resp hc, sampleKP_ok coin n resp hc,
    challengeP_ok coin n resp hc, oodIntroP_ok coin n resp hc, queryP_ok coin n resp hc, okS_refl, okS_refl_st,
    okS_refl_st2]

theorem innerPre_ok (hs : Hashes PS) (st : Setup) (sch : Schedule) (tPad rep : ℕ) (dom : ByteArray)
    (tr : Trace) (tb : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk) (ic : InnerCommit)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64)
    (prior : Array (List F128)) (words : List ℕ) :
    (okS.st Transcript).R
      (innerPre (asksCut coin n) hs st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words)
      (innerPre (asksS resp) hs st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words) := by
  unfold innerPre
  sim_walk [piopPZk_ok coin n resp hc, ligeritoPZk_ok coin n resp hc, okS_refl, okS_refl_st]

omit hc in
/-- **The PIOP's exact send count at `asksS`**: `piopZk`. -/
theorem piopPZk_exact (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace) (cap root : ByteArray)
    (extras : Array Claim) (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) {t t' : Transcript}
    {l l' : Array Hash.Msg} {o : ZerocheckProof × LincheckProof × Array (Array F128) × F128 × Array Switched}
    (hrun : ((piopPZk (asksS resp) st lay h tr cap root extras prior words).run t).go l = (.ok (o, t'), l')) :
    l'.size = l.size + piopZk st extras := by
  obtain ⟨l₁, hl₁, hz⟩ := zerocheckPZk_go resp hm st.digest cap root lay h tr t l
  unfold piopPZk at hrun
  rw [bind_go hz] at hrun
  dsimp only at hrun
  have h' := hrun
  rw [StateT.run_bind] at h'
  obtain ⟨_, _, h₁, -⟩ := JsonRT.go_bind_ok h'
  obtain ⟨full, hfold⟩ := lincheckPZk_fold resp _ _ _ _ _ _ _ _ h₁
  obtain ⟨l₂, hl₂, hl⟩ := lincheckPZk_go resp st.fold st.m lay h tr _ full _ l₁ hfold
  rw [bind_go hl] at hrun
  dsimp only at hrun
  rw [StateT.run_bind] at hrun
  obtain ⟨⟨u, t₃⟩, l₃', hk, hrun⟩ := JsonRT.go_bind_ok hrun
  obtain ⟨ht₃, hl₃⟩ := rankCheckP_go hk
  subst t₃ l₃'
  obtain ⟨l₃, hl₃, hrs⟩ := ringSwitchP_go resp tr (abcClaims st.m st.kLog _ _ ++ extras) (by simp [abcClaims]) _ l₂
  rw [bind_go hrs] at hrun
  obtain ⟨-, rfl⟩ := Prod.mk.inj hrun
  have hsz : (abcClaims st.m st.kLog (Zc.out st.m (Zc.coinsAt resp l.size) tr)
    (Lc.out st.fold st.m tr (Zc.out st.m (Zc.coinsAt resp l.size) tr) (Lc.coinsAt resp l₁.size (st.fold.kLog - 6))) ++
      extras).size = 2 + extras.size := by simp [abcClaims, Nat.add_comm]
  unfold piopZk
  omega

omit hc in
/-- **The shared phases' exact send count at `asksS`**: the PIOP's `piopZk`, then Ligerito's `k₀ + 7 + 11 R`; the
replay and the constraints send nothing. -/
theorem innerPre_exact (hsh : ByteArray → ByteArray) (st : Setup) (sch : Schedule) (tPad rep : ℕ) (dom : ByteArray)
    (tr : Trace) (tb : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk) (ic : InnerCommit)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64)
    (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) (hn : sch.n ≠ 0) (hk0 : 1 ≤ sch.k0)
    (hL : 2 ≤ sch.levels.size) (hq : ∀ j < sch.levels.size, (sch.levels.getD j default).q ≠ 0) {t t' : Transcript}
    {l l' : Array Hash.Msg} {o : F128 × Proof × Zk.Level0Msgs × Array (String × Zk.Lin)}
    (h : ((innerPre (asksS resp) (Hashes.ofSha512 hsh) st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt
      nonce prior words).run t).go l = (.ok (o, t'), l')) :
    l'.size = l.size + piopZk st extras + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) := by
  unfold innerPre at h
  rw [StateT.run_bind] at h
  obtain ⟨⟨⟨zp, lp, ss, T, sws⟩, t₁⟩, l₁, h1, h⟩ := JsonRT.go_bind_ok h
  have e1 := piopPZk_exact resp st _ _ tr _ _ extras prior words hm h1
  dsimp only at h
  rw [StateT.run_bind] at h
  obtain ⟨⟨⟨lg, zl, rec⟩, t₂⟩, l₂, h2, h⟩ := JsonRT.go_bind_ok h
  have e2 := (ligeritoPZk_exact resp hsh st.merkle sch _ cm0 _ _ _ _ rep tPad extra lanePad salt nonce hn hk0 hL hq
    h2).1
  dsimp only at h
  rw [bind_go (pure_go _ t₂ l₂)] at h
  dsimp only at h
  rw [bind_go (show ((get : TMW PS Transcript).run t₂).go l₂ = (.ok (t₂, t₂), l₂) from rfl)] at h
  obtain ⟨⟨rp, x⟩, -, h⟩ := liftV_bind_ok h
  dsimp only at h
  obtain ⟨lgc, -, h⟩ := liftV_bind_ok h
  obtain ⟨-, rfl⟩ := Prod.mk.inj h
  omega

/-- **The PIOP's send count at `asksCut`**, where it returns: `piopZk`. -/
theorem piopPZk_size (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (tr : Trace) (cap root : ByteArray)
    (extras : Array Claim) (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) {t t' : Transcript}
    {l l' : Array Hash.Msg} {o : ZerocheckProof × LincheckProof × Array (Array F128) × F128 × Array Switched}
    (hrun : ((piopPZk (asksCut coin n) st lay h tr cap root extras prior words).run t).go l = (.ok (o, t'), l')) :
    l'.size = l.size + piopZk st extras :=
  piopPZk_exact resp st lay h tr cap root extras prior words hm
    (piopPZk_ok coin n resp hc st lay h tr cap root extras prior words t l _ _ hrun)

/-- **The shared phases' send count at `asksCut`**, where they return: `piopZk`, then Ligerito's `k₀ + 7 + 11 R`. -/
theorem innerPre_size (hsh : ByteArray → ByteArray) (st : Setup) (sch : Schedule) (tPad rep : ℕ) (dom : ByteArray)
    (tr : Trace) (tb : Array F128) (cm0 : Commit) (extras : Array Claim) (pads : PadsZk) (ic : InnerCommit)
    (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64)
    (prior : Array (List F128)) (words : List ℕ) (hm : 14 ≤ st.m) (hn : sch.n ≠ 0) (hk0 : 1 ≤ sch.k0)
    (hL : 2 ≤ sch.levels.size) (hq : ∀ j < sch.levels.size, (sch.levels.getD j default).q ≠ 0) {t t' : Transcript}
    {l l' : Array Hash.Msg} {o : F128 × Proof × Zk.Level0Msgs × Array (String × Zk.Lin)}
    (h : ((innerPre (asksCut coin n) (Hashes.ofSha512 hsh) st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad
      salt nonce prior words).run t).go l = (.ok (o, t'), l')) :
    l'.size = l.size + piopZk st extras + (sch.k0 + 7 + 11 * (sch.levels.size - 1)) :=
  innerPre_exact resp hsh st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words hm hn hk0
    hL hq (innerPre_ok coin n resp hc _ st sch tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior
      words t l _ _ h)

end Slots

end FlockComplete.SimInner

namespace Claims.ZKMal

open Claims FlockSoundness.ZK
open FlockSoundness.Discharge
open CoinLayer
open FlockSoundness.Refine (fOf)

namespace Masked

/-- Table `j`'s pads layout at the deployed instance. -/
noncomputable abbrev innerLayE (x : Msg) (j : Fin (jOf x)) : _root_.Flock.Zk.PadLayout :=
  _root_.Flock.Zk.PadLayout.new (FlockDeploy.tabsOf (stsOf x))[j.val]!.m (FlockDeploy.tabsOf (stsOf x))[j.val]!.kLog
    (zkTab x j).sch.k0

theorem innerLayE_tab (x : Msg) (j : Fin (jOf x)) :
    innerLayE x j = _root_.Flock.Zk.PadLayout.new (stAt x j).m (stAt x j).c.kLog (zkTab x j).sch.k0 := by
  have hj := lt_of_jOf j
  have htab : (FlockDeploy.tabsOf (stsOf x))[j.val]! = _root_.Flock.Setup.ofCircuit (stAt x j) := by
    rw [getElem!_pos (FlockDeploy.tabsOf (stsOf x)) j.val (by simpa [FlockDeploy.tabsOf] using hj)]
    simp [FlockDeploy.tabsOf]
    rfl
  show _root_.Flock.Zk.PadLayout.new (FlockDeploy.tabsOf (stsOf x))[j.val]!.m
    (FlockDeploy.tabsOf (stsOf x))[j.val]!.kLog (zkTab x j).sch.k0 = _
  rw [htab]
  rfl

/-- Table `j`'s rep `r` honest pads at the tape `τ`. -/
noncomputable abbrev innerPadsE (x : Msg) (τ : UE.Tape) (j : Fin (jOf x)) (r : Fin 2) : FlockComplete.PadsZk :=
  FlockComplete.padsOf (UE.tapeZk τ) j.val r.val (innerLayE x j)

/-- **The phases hybrids 2 and 3 share** at the deployed instance (`mixE`'s arguments). -/
noncomputable def innerPreE (x : Msg) (w : Claims.Flock.Wit) (τ : UE.Tape) (c : Fin (refK x) → FlockDeploy.Coin)
    (n : ℕ) (j : Fin (jOf x)) (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit)
    (extras : Array _root_.Flock.Claim) (ic : FlockComplete.InnerCommit) :=
  FlockComplete.SimInner.innerPre (ioE c n) hsE
    (FlockDeploy.tabsOf (stsOf x))[j.val]! (zkTab x j).sch (zkTab x j).tPad r.val dom
    (trsE x w (UE.tapeZk τ))[j.val]!
    (FlockComplete.packed (trsE x w (UE.tapeZk τ))[j.val]! (FlockDeploy.tabsOf (stsOf x))[j.val]!.m) cm0 extras
    (innerPadsE x τ j r) ic
    ((UE.tapeZk τ).extra j.val) ((UE.tapeZk τ).lanePad j.val) ((UE.tapeZk τ).salt j.val r.val)
    ((UE.tapeZk τ).nonce j.val r.val) (priorE c j.val r.val) (FlockComplete.MaskRank.masksOf (stsOf x))[j.val]!

/-- The opened coins as the session's responses: round `k`'s coin's bytes, and a zero coin's past the opened rounds. -/
noncomputable def respE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (k : ℕ) : Msg :=
  if h : k < refK x then (c ⟨k, h⟩).bytes else (default : FlockDeploy.Coin).bytes

theorem coinOf_respE {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (k : ℕ) :
    FlockComplete.coinOf (respE c k) = fun i => slotAt c k i := by
  funext i
  by_cases h : k < refK x
  · simp only [respE, slotAt, h, ↓reduceDIte, FlockComplete.JsonRT.coinOf_bytes]
  · simp only [respE, slotAt, h, ↓reduceDIte]
    rw [FlockComplete.JsonRT.coinOf_bytes]
    unfold FlockDeploy.Coin.at
    split <;> rfl

/-- **The shared phases' send count at any `ZkTab`**: answered by any coins the answers decode to, from any body on, a
run of `innerPre` that returns has sent the PIOP's rounds and Ligerito's, so its inner proof begins `innerOff 0` rounds
after the PIOP's. -/
theorem innerPre_count {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) {coin : ℕ → ℕ → _root_.Flock.F128} {n : ℕ}
    {resp : ℕ → Msg} (hr : ∀ k, FlockComplete.coinOf (resp k) = coin k) {spec : _root_.Flock.SessionSpec} {rep : ℕ}
    {dom : ByteArray} {tr : FlockComplete.Trace} {tb : Array _root_.Flock.F128} {cm0 : FlockComplete.Commit}
    {extras : Array _root_.Flock.Claim} (hx : extras.size = spec.points * t.regions.size) {pads : FlockComplete.PadsZk}
    {ic : FlockComplete.InnerCommit} {extra lanePad : ℕ → ℕ → _root_.Flock.F128} {salt : ℕ → ℕ → ByteArray}
    {nonce : ℕ → ℕ → UInt64} {prior : Array (List _root_.Flock.F128)} {words : List ℕ}
    {T : _root_.Flock.Transcript} {l : Array Msg} {o T' l'}
    (ho : ((FlockComplete.SimInner.innerPre (FlockComplete.asksCut coin n) hsE (_root_.Flock.Setup.ofCircuit t) z.sch
      z.tPad rep dom tr tb cm0 extras pads ic extra lanePad salt nonce prior words).run T).go l = (.ok (o, T'), l')) :
    l'.size = l.size + (FlockComplete.piopRoundsZk spec t + innerOff 0 z.sch) := by
  obtain ⟨h25, -, hsm, hk0, -, ⟨hn7, h2, -⟩, hlv, -, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hk6 := z.wf.1.hk6
  rw [FlockComplete.SimInner.innerPre_size coin n resp hr _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
    (by show 14 ≤ t.m; omega) (by omega) hk0 h2 (fun i hi => (hlv i hi).q_ne_zero) ho]
  unfold FlockComplete.piopZk FlockComplete.piopRoundsZk innerOff
  have hm' : (_root_.Flock.Setup.ofCircuit t).m = t.m := rfl
  have hk' : (_root_.Flock.Setup.ofCircuit t).fold.kLog = t.c.kLog := rfl
  rw [hm', hk', hx]
  omega

/-- **Where the shared phases leave table `j`'s rep `r`**: begun at the rep's base, a run of `innerPreE` that returns
has sent the rep's PIOP and Ligerito, so its inner proof begins at `repSlot … (innerOff 0)`, the round of `ε` the cut
reads. -/
theorem innerPre_slot {x : Msg} {s spec} (hs : FlockDeploy.setupOf true x = some (s, spec, stsOf x))
    (w : Claims.Flock.Wit) (τ : UE.Tape) (c : Fin (refK x) → FlockDeploy.Coin) (n : ℕ) (j : Fin (jOf x)) (r : Fin 2)
    (dom : ByteArray) (cm0 : FlockComplete.Commit) (ic : FlockComplete.InnerCommit)
    (extras : Array _root_.Flock.Claim)
    (he : (FlockDeploy.tabsOf (stsOf x))[j.val]!.extra (ptsE c spec) = .ok extras)
    {l : Array Msg} (hl : l.size = repBase x (2 * j.val + r.val)) {o t' l'}
    (ho : ((innerPreE x w τ c n j r dom cm0 extras ic).run (_root_.Flock.Transcript.init #[] dom)).go l =
      (.ok (o, t'), l')) :
    l'.size = repSlot x (2 * j.val + r.val) (innerOff 0) := by
  have hj := lt_of_jOf j
  have hr := r.isLt
  have hst : (stsOf x)[j.val]! = stAt x j := getElem!_pos (stsOf x) j.val hj
  have htab : (FlockDeploy.tabsOf (stsOf x))[j.val]! = _root_.Flock.Setup.ofCircuit (stAt x j) := by
    rw [getElem!_pos (FlockDeploy.tabsOf (stsOf x)) j.val (by simpa [FlockDeploy.tabsOf] using hj)]
    simp [FlockDeploy.tabsOf]
    rfl
  have hz := (zkTab x j).hz
  have hx : extras.size = spec.points * (stAt x j).regions.size := by
    rw [htab] at he
    rw [FlockDeploy.extraClaims_size (st := stAt x j) he, Nat.mul_comm]
    simp [ptsE]
  unfold innerPreE ioE at ho
  rw [htab] at ho
  unfold repSlot
  rw [hs]
  simp only [show (2 * j.val + r.val) / 2 = j.val by omega, hst, hz]
  rw [innerPre_count (zkTab x j) (coinOf_respE c) hx ho, hl, repBase_eq hs, Nat.add_assoc]

theorem val_mul_add (a b d : _root_.Flock.F128) :
    FlockLevel3.GF128.val (FlockSoundness.Refine.fOf a * FlockSoundness.Refine.fOf b + FlockSoundness.Refine.fOf d) =
      a * b + d := by
  rw [FlockLevel3.GF128.mul_eq, FlockLevel3.GF128.add_eq]
  rfl

theorem val_add_of (b d : _root_.Flock.F128) :
    FlockLevel3.GF128.val (FlockSoundness.Refine.fOf b + FlockSoundness.Refine.fOf d) = b + d := by
  rw [FlockLevel3.GF128.add_eq]
  rfl

/-- The tape's pad `k` of table `i`'s rep `r` is the cell's, at its index. -/
theorem tapeH_eq (τ : UE.Tape) {i : ℕ} (hc : i < Claims.Flock.zkTableCap) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    FlockSoundness.Refine.fOf ((UE.tapeZk τ).h i r.val k.val) = (τ ⟨i, hc⟩).1.2.2.1 r k := by
  show FlockSoundness.Refine.fOf (fAt 0 (fun r => fAt 0 ((cellAt τ i).1.2.2.1 r) k.val) r.val) = _
  rw [cellAt_lt τ hc, fAt_lt _ _ r.isLt]
  exact fAt_lt _ _ k.isLt

theorem tapeMu_eq (τ : UE.Tape) {i : ℕ} (hc : i < Claims.Flock.zkTableCap) (r : Fin 2) (k : Fin (2 ^ 64 + 4)) :
    FlockSoundness.Refine.fOf ((UE.tapeZk τ).mu i r.val k.val) = (τ ⟨i, hc⟩).1.2.2.2.2.2.1 r k := by
  show FlockSoundness.Refine.fOf (fAt 0 (fun r => fAt 0 ((cellAt τ i).1.2.2.2.2.2.1 r) k.val) r.val) = _
  rw [cellAt_lt τ hc, fAt_lt _ _ r.isLt]
  exact fAt_lt _ _ k.isLt

theorem tapePadH_eq (τ : UE.Tape) {i : ℕ} (hc : i < Claims.Flock.zkTableCap) (r : Fin 2)
    (k : Fin _root_.Flock.Zk.K_PAD) :
    FlockSoundness.Refine.fOf ((UE.tapeZk τ).padH i r.val k.val) = (τ ⟨i, hc⟩).1.2.2.2.1 r k := by
  show FlockSoundness.Refine.fOf (fAt 0 (fun r => fAt 0 ((cellAt τ i).1.2.2.2.1 r) k.val) r.val) = _
  rw [cellAt_lt τ hc, fAt_lt _ _ r.isLt]
  exact fAt_lt _ _ k.isLt

theorem tapePadMu_eq (τ : UE.Tape) {i : ℕ} (hc : i < Claims.Flock.zkTableCap) (r : Fin 2)
    (k : Fin _root_.Flock.Zk.K_PAD) :
    FlockSoundness.Refine.fOf ((UE.tapeZk τ).padMu i r.val k.val) = (τ ⟨i, hc⟩).1.2.2.2.2.1 r k := by
  show FlockSoundness.Refine.fOf (fAt 0 (fun r => fAt 0 ((cellAt τ i).1.2.2.2.2.1 r) k.val) r.val) = _
  rw [cellAt_lt τ hc, fAt_lt _ _ r.isLt]
  exact fAt_lt _ _ k.isLt

private theorem get_append_right' (a b : Array _root_.Flock.F128) {k : ℕ} (hk : k < b.size) :
    (a ++ b)[a.size + k]! = b[k]! := by
  rw [getElem!_pos (a ++ b) _ (by simp; omega), getElem!_pos b k hk, Array.getElem_append_right (by omega)]
  simp

/-- A cell's base at a `ZkTab`'s sizes. -/
noncomputable abbrev baseAt {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (cell : ExeCell) :=
  (exeRead (fits_zkTab PE z) (hiEmbOf z.table.sch.levels (hi_le z)) cell).1

/-- Table `i`'s rep `r` honest pads at the tape `τ` and a `ZkTab`'s layout. -/
noncomputable abbrev padsAt {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (τ : UE.Tape) (i r : ℕ) :
    FlockComplete.PadsZk :=
  FlockComplete.padsOf (UE.tapeZk τ) i r (_root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0)

/-- **The tape's pads are the cell's base, entry by entry**, at any `ZkTab`: `h ‖ pad_h` at pad `p`'s layout index is
the table's pad `p` (`hFull`), `μ ‖ pad_μ` there is the base's `μ`, and entry `n_E + 4 + k` of each is padding symbol
`k`. -/
theorem pads_base {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (τ : UE.Tape) {i : ℕ}
    (hc : i < Claims.Flock.zkTableCap) (r : Fin 2) (cz : Composed.CoinsZK (Composed.coinedOf PE z.table t).Rest) :
    let pd := padsAt z τ i r.val
    let nE := (Composed.coinedOf PE z.table t).z.nE
    let B := baseAt z (τ ⟨i, hc⟩)
    (pd.h ++ pd.padH).size = nE + 4 + (Composed.coinedOf PE z.table t).z.nPad ∧
      (∀ p, fOf (pd.h ++ pd.padH)[Composed.padIdx p]! =
        ((Composed.coinedOf PE z.table t).T cz).tab.hFull (B.2.2.1 r) p) ∧
      (∀ p, fOf (pd.mu ++ pd.padMu)[Composed.padIdx p]! = B.2.2.2.2.2.1 r p) ∧
      (∀ k : Fin (Composed.coinedOf PE z.table t).z.nPad,
        fOf (pd.h ++ pd.padH)[nE + 4 + k.val]! = B.2.2.2.1 r k) ∧
      ∀ k : Fin (Composed.coinedOf PE z.table t).z.nPad,
        fOf (pd.mu ++ pd.padMu)[nE + 4 + k.val]! = B.2.2.2.2.1 r k := by
  intro pd nE B
  set T := UE.tapeZk τ with hT
  set L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0 with hLy
  have hz := fits_zkTab PE z
  have hE64 : nE ≤ 2 ^ 64 := hz.nE
  have hE : nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hfa : L.fa < L.fb := Composed.ZerocheckMasked.fa_lt_fb L
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have htx : L.tx = L.hab + 1 := rfl
  have hty : L.ty = L.hab + 2 := rfl
  have htw : L.tw = L.hab + 3 := rfl
  have hlen : L.len = nE + 4 := by rw [hE]; rfl
  have hhs : pd.h.size = L.len := FlockComplete.padsOf_size T i r.val L
  have hpH : pd.padH.size = _root_.Flock.Zk.K_PAD := by simp [pd, FlockComplete.padsOf]
  have hms : pd.mu.size = L.len := by
    simp [pd, FlockComplete.padsOf]
    rfl
  have hpM : pd.padMu.size = _root_.Flock.Zk.K_PAD := by simp [pd, FlockComplete.padsOf]
  have hget : ∀ k (hk : k < 2 ^ 64 + 4), k < L.len → k ≠ L.hab → k ≠ L.tw →
      fOf (pd.h ++ pd.padH)[k]! = (τ ⟨i, hc⟩).1.2.2.1 r ⟨k, hk⟩ := fun k hk h1 h2 h3 => by
    rw [FlockComplete.get_append_left _ _ (by rw [hhs]; exact h1), FlockComplete.padsOf_get T _ _ L k h1 h2 h3]
    exact tapeH_eq τ hc r ⟨k, hk⟩
  have hEv : ∀ b : Fin 2, (hEmb hz (.inr b)).val = L.hab + 1 + b.val := fun b => by
    show nE + 1 + b.val = _
    rw [hE]
  have hfaE : L.fa < nE := by omega
  have hfbE : L.fb < nE := by omega
  have ex : hEmb hz (.inr 0) = ⟨L.tx, by omega⟩ := Fin.ext (hEv 0)
  have ey : hEmb hz (.inr 1) = ⟨L.ty, by omega⟩ := Fin.ext (hEv 1)
  refine ⟨?_, ?_, fun p => ?_, fun k => ?_, fun k => ?_⟩
  · rw [Array.size_append, hhs, hpH, hlen]
    rfl
  · rintro (k | p)
    · have hk : k.val < nE := k.isLt
      exact hget k.val (by omega) (by omega) (by omega) (by omega)
    · fin_cases p
      · show fOf (pd.h ++ pd.padH)[nE + 1]! = (τ ⟨i, hc⟩).1.2.2.1 r (hEmb hz (.inr 0))
        rw [ex, ← hget L.tx (by omega) (by omega) (by omega) (by omega), hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[nE + 2]! = (τ ⟨i, hc⟩).1.2.2.1 r (hEmb hz (.inr 1))
        rw [ey, ← hget L.ty (by omega) (by omega) (by omega) (by omega), hE]
        rfl
      · show fOf (pd.h ++ pd.padH)[nE + 0]! =
          (τ ⟨i, hc⟩).1.2.2.1 r ⟨L.fa, by omega⟩ * (τ ⟨i, hc⟩).1.2.2.1 r ⟨L.fb, by omega⟩
        rw [← hget L.fa (by omega) (by omega) (by omega) (by omega),
          ← hget L.fb (by omega) (by omega) (by omega) (by omega), show nE + 0 = L.hab by omega,
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega), FlockComplete.padsOf_hab,
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega),
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega), FlockSoundness.Refine.fOf_mul]
      · show fOf (pd.h ++ pd.padH)[nE + 3]! =
          (τ ⟨i, hc⟩).1.2.2.1 r (hEmb hz (.inr 0)) * (τ ⟨i, hc⟩).1.2.2.1 r (hEmb hz (.inr 1))
        rw [ex, ey, ← hget L.tx (by omega) (by omega) (by omega) (by omega),
          ← hget L.ty (by omega) (by omega) (by omega) (by omega), show nE + 3 = L.tw by omega,
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega), FlockComplete.padsOf_tw,
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega),
          FlockComplete.get_append_left _ _ (by rw [hhs]; omega), FlockSoundness.Refine.fOf_mul]
  · have hp : Composed.padIdx p < nE + 4 := by
      rcases p with k | o
      · exact Nat.lt_add_right 4 k.isLt
      · have ho : (![1, 2, 0, 3] : Fin 4 → ℕ) o < 4 := by fin_cases o <;> decide
        exact Nat.add_lt_add_left ho nE
    rw [FlockComplete.get_append_left _ _ (by rw [hms]; omega),
      show pd.mu[Composed.padIdx p]! = T.mu i r.val (Composed.padIdx p) from
        Composed.Zerocheck.get_map_range _ (by show _ < L.len; omega)]
    exact tapeMu_eq τ hc r (padEmb' hz p)
  · have hk := k.isLt
    rw [show nE + 4 + k.val = pd.h.size + k.val by rw [hhs, hlen], get_append_right' _ _ (by rw [hpH]; exact hk),
      show pd.padH[k.val]! = T.padH i r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tapePadH_eq τ hc r ⟨k.val, hk⟩
  · have hk := k.isLt
    rw [show nE + 4 + k.val = pd.mu.size + k.val by rw [hms, hlen], get_append_right' _ _ (by rw [hpM]; exact hk),
      show pd.padMu[k.val]! = T.padMu i r.val k.val from Composed.Zerocheck.get_map_range _ hk]
    exact tapePadMu_eq τ hc r ⟨k.val, hk⟩

/-- **A table's triple openings are the session's** at the honest pads, at any `ZkTab`, tape and coins whose `ε` is
the table's `ζ`. -/
theorem inner_open {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (τ : UE.Tape) {i : ℕ}
    (hc : i < Claims.Flock.zkTableCap) (r : Fin 2) (cz : Composed.CoinsZK (Composed.coinedOf PE z.table t).Rest)
    {cs : FlockComplete.Replay.InZ.Challenges} (hε : cs.ce 0 = (cz.rest : Composed.RestOf z.table t).zeta r) :
    let m := ((Composed.coinedOf PE z.table t).T cz).tab.innerMsg r ((baseAt z (τ ⟨i, hc⟩)).2.2.1 r)
    let L := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog z.sch.k0
    FlockLevel3.GF128.val m.1 = FlockComplete.Replay.InZ.rho L (padsAt z τ i r.val) cs ∧
      FlockLevel3.GF128.val m.2 = FlockComplete.Replay.InZ.sigma L (padsAt z τ i r.val) := by
  intro m L
  obtain ⟨-, hf, -⟩ := pads_base z τ hc r cz
  set pd := padsAt z τ i r.val with hpd
  have hE : (Composed.coinedOf PE z.table t).z.nE = L.hab := by
    show L.len - 4 = L.hab
    simp only [_root_.Flock.Zk.PadLayout.len, _root_.Flock.Zk.PadLayout.tw]
    omega
  have hfa : L.fa < L.fb := Composed.ZerocheckMasked.fa_lt_fb L
  have hfb : L.fb < L.hab := Composed.ZerocheckMasked.fb_lt_hab L
  have hlen : L.len = L.hab + 4 := rfl
  have hl : ∀ k, k < L.len → (pd.h ++ pd.padH)[k]! = pd.h[k]! := fun k hk =>
    FlockComplete.get_append_left _ _ (by rw [hpd, FlockComplete.padsOf_size]; exact hk)
  have hfaE : L.fa < (Composed.coinedOf PE z.table t).z.nE := by omega
  have hfbE : L.fb < (Composed.coinedOf PE z.table t).z.nE := by omega
  have hA : fOf pd.h[L.fa]! = ((baseAt z (τ ⟨i, hc⟩)).2.2.1 r).1 ⟨L.fa, hfaE⟩ := by
    rw [← hl _ (by omega)]
    exact hf (.inl ⟨L.fa, hfaE⟩)
  have hB : fOf pd.h[L.fb]! = ((baseAt z (τ ⟨i, hc⟩)).2.2.1 r).1 ⟨L.fb, hfbE⟩ := by
    rw [← hl _ (by omega)]
    exact hf (.inl ⟨L.fb, hfbE⟩)
  have hX : fOf pd.h[L.tx]! = ((baseAt z (τ ⟨i, hc⟩)).2.2.1 r).2.1 := by
    rw [← hl _ (by show L.hab + 1 < _; omega), show L.tx = _ from (congrArg (· + 1) hE).symm]
    exact hf (.inr 0)
  have hY : fOf pd.h[L.ty]! = ((baseAt z (τ ⟨i, hc⟩)).2.2.1 r).2.2 := by
    rw [← hl _ (by show L.hab + 2 < _; omega), show L.ty = _ from (congrArg (· + 2) hE).symm]
    exact hf (.inr 1)
  constructor
  · show _ = cs.ce 0 * pd.h[L.fa]! + pd.h[L.tx]!
    rw [← val_mul_add, hε, hA, hX]
    rfl
  · show _ = pd.h[L.fb]! + pd.h[L.ty]!
    rw [← val_add_of, hB, hY]
    rfl

/-- **The cut's triple openings are the session's** at the honest pads, `ε` the coin at round `L` where the inner proof
begins (`innerPre_slot`): the cut's `inner r` is `ζ·h_fa + h_tx`, `h_fb + h_ty` at the tape's free pads (`innerMsg`),
`ζ` read at that round, and the tape's free pads are the executable's (`exeTape`). -/
theorem innerTripleE (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) {L : ℕ} (hL : L = repSlot x (2 * j.val + r.val) (innerOff 0)) :
    ((srcE x c w τ j.val).rep r.val).rhoIn =
        FlockComplete.Replay.InZ.rho (innerLayE x j) (innerPadsE x τ j r)
          (FlockComplete.SimInner.cutCoins (fun k i => slotAt c k i) L) ∧
      ((srcE x c w τ j.val).rep r.val).sigmaIn =
        FlockComplete.Replay.InZ.sigma (innerLayE x j) (innerPadsE x τ j r) := by
  subst hL
  have hsrc : (srcE x c w τ j.val).rep r.val = repSrcCut PE x (czExe PE x c) (cutE x c w τ) j r := by
    simp only [srcE, tabSrcCut, j.isLt, r.isLt, ↓reduceDIte]
  rw [hsrc, innerPadsE, innerLayE_tab]
  exact inner_open (zkTab x j) τ (lt_of_lt_of_le j.isLt (jOf_le_cap x)) r (czExe PE x c j) rfl

theorem val_add_mul (a b d : _root_.Flock.F128) :
    FlockLevel3.GF128.val (FlockSoundness.Refine.fOf a + FlockSoundness.Refine.fOf b * FlockSoundness.Refine.fOf d) =
      a + b * d := by
  rw [FlockLevel3.GF128.mul_eq, FlockLevel3.GF128.add_eq]
  rfl

/-- A cut's `Y` that was sent is the view's. -/
theorem cut_Y1_of_ne {F K W Salt Seed D Hi VL : Type} [Field F] [Field K] [CharP F 2]
    {T : FlockSoundness.ZK.Table F K W Salt Seed D Hi VL} {S : T.Sent} {v : T.PreView} {r : Fin 2}
    (h : (T.cut S v).Y1 r ≠ none) : (T.cut S v).Y1 r = some (v.Y1 r) := by
  by_cases hf : S.fin r
  · simp [FlockSoundness.ZK.Table.cut, hf]
  · exact absurd (by simp [FlockSoundness.ZK.Table.cut, hf]) h

/-- **`yAt` entry by entry**: where each exposed pad, each of the four tail pads in `yAt`'s order and each padding entry
reads as `g` at its index, so does every entry. -/
theorem yAt_of {nE nPad : ℕ} (Y1 : FlockSoundness.ZK.PadIdx nE → FlockLevel3.GF128) (Y2 : Fin nPad → FlockLevel3.GF128)
    (i : Fin (nE + 4 + nPad)) (g : ℕ → _root_.Flock.F128)
    (hlo : ∀ k (hk : k < nE), FlockLevel3.GF128.val (Y1 (.inl ⟨k, hk⟩)) = g k)
    (hmid : ∀ o : Fin 4, FlockLevel3.GF128.val (Y1 (.inr ((![2, 0, 1, 3] : Fin 4 → Fin 4) o))) = g (nE + o.val))
    (hhi : ∀ k : Fin nPad, FlockLevel3.GF128.val (Y2 k) = g (nE + 4 + k.val)) :
    yAt Y1 Y2 i = g i.val := by
  unfold yAt
  split_ifs with h1 h2
  · exact hlo _ h1
  · have key := hmid ⟨i.val - nE, by omega⟩
    rw [show nE + (i.val - nE) = i.val by omega] at key
    exact key
  · have key := hhi ⟨i.val - (nE + 4), by have := i.isLt; omega⟩
    rw [show nE + 4 + (i.val - (nE + 4)) = i.val by omega] at key
    exact key

/-- **`yAt` is an array's `a + β·m`** where pad `p` is entry `padIdx p` of `a + β·m` and padding symbol `k` entry
`n_E + 4 + k`. -/
theorem yAt_range {nE nPad : ℕ} (Y1 : FlockSoundness.ZK.PadIdx nE → FlockLevel3.GF128)
    (Y2 : Fin nPad → FlockLevel3.GF128) (a m : Array _root_.Flock.F128) (β : _root_.Flock.F128)
    (ha : a.size = nE + 4 + nPad)
    (h1 : ∀ p, Y1 p = fOf a[Composed.padIdx p]! + fOf β * fOf m[Composed.padIdx p]!)
    (h2 : ∀ k : Fin nPad, Y2 k = fOf a[nE + 4 + k.val]! + fOf β * fOf m[nE + 4 + k.val]!) :
    Array.ofFn (yAt Y1 Y2) = (Array.range a.size).map fun i => a[i]! + β * m[i]! := by
  refine Array.ext (by simp [ha]) fun i hi _ => ?_
  rw [Array.getElem_ofFn, Array.getElem_map, Array.getElem_range]
  refine yAt_of Y1 Y2 _ (fun i => a[i]! + β * m[i]!) (fun k hk => ?_) (fun o => ?_) (fun k => ?_)
  · rw [h1, val_add_mul]
    rfl
  · rw [h1, val_add_mul]
    fin_cases o <;> rfl
  · rw [h2, val_add_mul]

/-- **A table's `Y` is the session's** at the honest pads, at any `ZkTab`, tape and coins whose `β` is the table's:
`Y₁ = h + β·μ` and `Y₂ = pad_h + β·pad_μ` read in `yAt`'s order are `h ‖ pad_h + β·(μ ‖ pad_μ)`. -/
theorem inner_y {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t) (τ : UE.Tape) {i : ℕ}
    (hc : i < Claims.Flock.zkTableCap) (r : Fin 2) (cz : Composed.CoinsZK (Composed.coinedOf PE z.table t).Rest)
    {cs : FlockComplete.Replay.InZ.Challenges} (hβ : cs.cb 0 = cz.beta r) :
    let B := baseAt z (τ ⟨i, hc⟩)
    Array.ofFn (yAt
        (fun p => ((Composed.coinedOf PE z.table t).T cz).tab.hFull (B.2.2.1 r) p + fOf (cz.beta r) * B.2.2.2.2.2.1 r p)
        (fun k => B.2.2.2.1 r k + fOf (cz.beta r) * B.2.2.2.2.1 r k)) =
      FlockComplete.Replay.InZ.y (padsAt z τ i r.val) cs := by
  intro B
  obtain ⟨hsz, hf, hfm, hg, hgm⟩ := pads_base z τ hc r cz
  exact (yAt_range _ _ _ _ (cz.beta r) hsz
    (fun p => (congrArg₂ (· + fOf (cz.beta r) * ·) (hf p) (hfm p)).symm)
    (fun k => (congrArg₂ (· + fOf (cz.beta r) * ·) (hg k) (hgm k)).symm)).trans (by rw [← hβ]; rfl)

/-- **The cut's `Y` is the session's** at the honest pads, `β` the coin two rounds after the inner proof begins
(`betaSlot`), wherever the cut sent it: the cut's `Y₁ = h + β·μ` and `Y₂ = pad_h + β·pad_μ` (`ZK.Table.view`) read in
`yAt`'s order are `h ‖ pad_h + β·(μ ‖ pad_μ)` at the tape's pads, `h_ab` and `h_tw` the products `padsOf` sets. -/
theorem innerYE {x : Msg} {s spec} (hs : FlockDeploy.setupOf true x = some (s, spec, stsOf x))
    (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape) (j : Fin (jOf x)) (r : Fin 2)
    {L : ℕ} (hL : L = repSlot x (2 * j.val + r.val) (innerOff 0)) (hY : (cutE x c w τ j).Y1 r ≠ none) :
    ((srcE x c w τ j.val).rep r.val).y =
      FlockComplete.Replay.InZ.y (innerPadsE x τ j r)
        (FlockComplete.SimInner.cutCoins (fun k i => slotAt c k i) L) := by
  have hj := lt_of_jOf j
  have hr := r.isLt
  have hst : (stsOf x)[j.val]! = stAt x j := getElem!_pos (stsOf x) j.val hj
  have hsrc : (srcE x c w τ j.val).rep r.val = repSrcCut PE x (czExe PE x c) (cutE x c w τ) j r := by
    simp only [srcE, tabSrcCut, j.isLt, r.isLt, ↓reduceDIte]
  have hbs : betaSlot x j.val r.val = L + 2 := by
    subst hL
    unfold betaSlot repSlot innerOff
    rw [hs]
    simp only [show (2 * j.val + r.val) / 2 = j.val by omega, hst, (zkTab x j).hz]
    omega
  have hβ : (czExe PE x c j).beta r = slotAt c (L + 2) 0 := by
    show betaAt c j.val r.val = _
    unfold betaAt
    rw [hbs]
  have hY1 : (cutE x c w τ j).Y1 r = some _ := cut_Y1_of_ne hY
  rw [hsrc, innerPadsE, innerLayE_tab]
  simp only [repSrcCut, hY1]
  exact inner_y (zkTab x j) τ (lt_of_lt_of_le j.isLt (jOf_le_cap x)) r (czExe PE x c j) hβ.symm

/-- **`InnerSrcE`'s `triple`**: wherever the shared phases reach table `j`'s rep `r` inner proof, the cut's source
carries the session's `ρ_in`, `σ_in` at round `l'.size`'s coin (`innerPre_slot`, `innerTripleE`). -/
theorem innerSrcE_triple {x : Msg} {s spec} (hs : FlockDeploy.setupOf true x = some (s, spec, stsOf x))
    (w : Claims.Flock.Wit) (τ : UE.Tape) (c : Fin (refK x) → FlockDeploy.Coin) (n : ℕ) (j : Fin (jOf x)) (r : Fin 2)
    (dom : ByteArray) (cm0 : FlockComplete.Commit) (ic : FlockComplete.InnerCommit)
    (extras : Array _root_.Flock.Claim)
    (he : (FlockDeploy.tabsOf (stsOf x))[j.val]!.extra (ptsE c spec) = .ok extras)
    {l : Array Msg} (hl : l.size = repBase x (2 * j.val + r.val)) {o t' l'}
    (ho : ((innerPreE x w τ c n j r dom cm0 extras ic).run (_root_.Flock.Transcript.init #[] dom)).go l =
      (.ok (o, t'), l')) :
    l'.size < n →
      ((srcE x c w τ j.val).rep r.val).rhoIn =
          FlockComplete.Replay.InZ.rho (innerLayE x j) (innerPadsE x τ j r)
            (FlockComplete.SimInner.cutCoins (fun k i => slotAt c k i) l'.size) ∧
        ((srcE x c w τ j.val).rep r.val).sigmaIn =
          FlockComplete.Replay.InZ.sigma (innerLayE x j) (innerPadsE x τ j r) :=
  fun _ => innerTripleE x c w τ j r (innerPre_slot hs w τ c n j r dom cm0 ic extras he hl ho)

/-- **What hybrid 2's inner proof reads from the cut** (`SimInner`'s open content): at a live statement and a witness in
the deployed relation, at any opened coins `c` and stop `n` at which no refusal is seen, wherever the phases hybrids 2
and 3 share (`innerPreE`) reach table `j`'s rep `r` inner proof after `L` bodies with the constraints `cons`, the cut's
source carries the session's inner values at the honest pads (`InnerSrc`): `ρ`, `σ` at round `L`'s coin, the batched
constraint and `τ`'s commitment at round `L + 1`'s, and `Y` at round `L + 2`'s, each where its round is answered. -/
def InnerSrcE : Prop :=
  ∀ x, Live x → ∀ w, RZk x w → ∀ (τ : UE.Tape) (c : Fin (refK x) → FlockDeploy.Coin) (n : ℕ), ¬ Refused x c n →
    ∀ s spec, FlockDeploy.setupOf true x = some (s, spec, stsOf x) →
    ∀ (j : Fin (jOf x)) (r : Fin 2) (dom : ByteArray) (cm0 : FlockComplete.Commit) (ic : FlockComplete.InnerCommit)
      (extras : Array _root_.Flock.Claim),
      (FlockDeploy.tabsOf (stsOf x))[j.val]!.extra (ptsE c spec) = .ok extras →
    ∀ l : Array Msg, l.size = repBase x (2 * j.val + r.val) →
    ∀ o t' l', ((innerPreE x w τ c n j r dom cm0 extras ic).run (_root_.Flock.Transcript.init #[] dom)).go l =
        (.ok (o, t'), l') →
      FlockComplete.SimInner.InnerSrc (fun k i => slotAt c k i) n _root_.Flock.Sha512.hash (innerLayE x j)
        (innerPadsE x τ j r) o.2.2.2 ((srcE x c w τ j.val).rep r.val) l'.size

/-- **`SimInner` from what the cut carries for the inner proof**: hybrids 2 and 3 run the same shared phases
(`repMix_eq`), and where those reach the inner proof, `innerCut` on the cut's source and `innerP` on the honest pads
send the same bodies and agree up to what `eraseZ` forgets (`innerCut_alike`). -/
theorem simInner_of (h : InnerSrcE) : SimInner := by
  intro x hx w hw τ c n hn s spec hs j r dom cm0 ic extras he l hl
  unfold mixE
  rw [FlockComplete.SimInner.repMix_eq 2 le_rfl, FlockComplete.SimInner.repMix_eq (2 + 1) (by omega)]
  refine FlockComplete.SimInner.go_bind_congr_r fun o t' l' ho => ?_
  rw [ite_eq_left le_rfl, ite_eq_right (by omega)]
  exact FlockComplete.SimInner.innerCut_alike (fun i i' e => by simp only [FlockComplete.eraseZ, e])
    (h x hx w hw τ c n hn s spec hs j r dom cm0 ic extras he l hl o t' l' ho)

end Masked

end Claims.ZKMal
