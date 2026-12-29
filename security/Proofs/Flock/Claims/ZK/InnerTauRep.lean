module

public import Proofs.Flock.Claims.Complete.ZkTables.RepSplit
public import Proofs.Flock.Claims.ZK.InnerBatched
public import Proofs.Flock.Claims.ZK.InnerTauVal
public import Proofs.Flock.Claims.ZK.PiopSrcLc
public import Proofs.Flock.Claims.ZK.SimSession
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
import Proofs.Flock.Claims.Complete.Zk.ConsCoins
import Proofs.Flock.Claims.Complete.Zk.ConsReplay
import Proofs.Flock.Claims.Complete.Zk.Json.Session
import Proofs.Flock.Claims.Complete.Zk.RingSwitch
import Proofs.Flock.Claims.Complete.ZkTables.RepRuns
import Proofs.Flock.Claims.Complete.ZkTables.Scope
import Proofs.Flock.Soundness.Discharge.ZkExec.PlaysRep
import Proofs.Flock.Soundness.Discharge.ZkExec.VerdictInner
import Proofs.Flock.Soundness.Refine.Arith

/-!
# `TauRep`: the inner proof's first five rows

At `InnerAt`, `cons` is `Zk.replay`'s three constraints, the two ring-switch rows, then `ligeritoConstraints`. The
replay reads the masked proof `proofR` under the transcript's coins, and both are the model's: the proof's masked
values are the view's (`PiopSrcVals`, `PiopSrcLc`) and the coins are `czExe`'s (`Replay.replay_coins`). So rows 0–4
are `rowsOf`'s `rowCEval`, `rowAB`, `rowLC`, `rowRsAb` and `rowRsC` by coefficient.

* **`viewMasked`**: the view's masked message at a layout index is the cut source's.
* **`coinsAt_respOf`**, **`lcCoinsAt_respOf`**: the replay's zerocheck and lincheck coins on `respOf c` are `zcCoins`
  and `lcCoins` on `slotAt c`.
* **`zc_eq`**, **`lcRounds_eq`**, **`zp_eq`**: the masked proof's zerocheck, lincheck rounds and `z_partial` are
  `zcOf`, `lcRoundsOf` and `zPartialOf` on the view.
* **`folded_unique`**: two folds that realize one statement fold alike, so the executable's folded entries are
  `combvOf`.
* **`innerPre_cutE`**: the inner run answered by `asksCut` that returns is the one answered by `asksS`.
* **`tauRep_any`**: the first five rows at any `ZkTab`, coins, first round and masked values, from `zc_any`,
  `lcRounds_any`, `zp_any` and `PiopReads`.
* **`tauRep`**: `TauRep`; **`innerTauVal_of_tauLig`**: `TauLig → InnerTauVal`.
-/

@[expose] public section

namespace Claims.ZKMal
open Claims FlockSoundness.ZK
open FlockSoundness.Discharge
open CoinLayer
open FlockSoundness.Refine (fOf)
namespace Masked
open FlockComplete Flock.With

/-- `addConst` moves only the constant. -/
theorem addConst_a (l : _root_.Flock.Zk.Lin) (k : _root_.Flock.F128) : (l.addConst k).a = l.a := rfl

/-- Two folds that realize one statement fold the same arguments to the same array. -/
theorem folded_unique (S : FlockSoundness.Model.Statement) (cf cf' : _root_.Flock.CircuitFold)
    (hc : FlockSoundness.Refine.FoldRealizes cf S) (hc' : FlockSoundness.Refine.FoldRealizes cf' S)
    (α β : _root_.Flock.F128) (lw ρ ts w w' : Array _root_.Flock.F128) (hlw : lw.size = 64)
    (hρ : ρ.size = S.kLog - 6) (h : cf.folded α β lw ρ ts = .ok w) (h' : cf'.folded α β lw ρ ts = .ok w') :
    w = w' := by
  obtain ⟨v, hv, hvsz, rfl⟩ := hc.folded _ _ _ _ _ w h
  obtain ⟨v', hv', hvsz', rfl⟩ := hc'.folded _ _ _ _ _ w' h'
  have hvv : v = v' := by
    refine Array.ext (hvsz.trans hvsz'.symm) fun i h1 h2 => ?_
    rw [← getElem!_pos v i h1, ← getElem!_pos v' i h2]
    exact FlockSoundness.Refine.fOf_injective
      ((hc.fold α lw ρ v hlw hρ hv ⟨i, hvsz ▸ h1⟩).trans
        (hc'.fold α lw ρ v' hlw hρ hv' ⟨i, hvsz ▸ h1⟩).symm)
  rw [hvv, hc.pin, hc'.pin]

/-- **The inner run answered by `asksCut` that returns** is the one answered by `asksS` at the same coins
(`InnerBatched`'s private `innerPre_cut`, stated here for `TauRep` and `TauLig`). -/
theorem innerPre_cutE {coin : ℕ → ℕ → _root_.Flock.F128} {n : ℕ} {resp : ℕ → Msg}
    (hr : ∀ k, coinOf (resp k) = coin k) (hs : _root_.Flock.Hashes FlockComplete.PS) (st : _root_.Flock.Setup)
    (sch : _root_.Flock.Schedule) (tPad rep : ℕ) (dom : ByteArray) (tr : FlockComplete.Trace)
    (t : Array _root_.Flock.F128) (cm0 : Commit) (extras : Array _root_.Flock.Claim) (pads : PadsZk)
    (ic : InnerCommit) (extra lanePad : ℕ → ℕ → _root_.Flock.F128) (salt : ℕ → ℕ → ByteArray)
    (nonce : ℕ → ℕ → UInt64) (prior : Array (List _root_.Flock.F128)) (words : List ℕ) :
    (cutS.st _root_.Flock.Transcript).R
      (SimInner.innerPre (asksCut coin n) hs st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce
        prior words)
      (SimInner.innerPre (asksS resp) hs st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce
        prior words) := by
  unfold SimInner.innerPre piopPZk rankCheckP
  sim_walk [zerocheckPZk_cut hr, lincheckPZk_cut hr, ringSwitchP_cut hr, ligeritoPZk_cut hr, cutS_reflT, cutS_refl]

/-! ## At any table and coins -/

section AnyTable

local notation "𝔽" => FlockLevel3.GF128

/-- The replay's zerocheck coins on answers that decode to `coin`, from round `L` on, are `zcCoins`. -/
theorem coinsAt_any {resp : ℕ → Msg} {coin : ℕ → ℕ → _root_.Flock.F128} (hr : ∀ k, coinOf (resp k) = coin k) (L : ℕ) :
    Replay.Zc.coinsAt resp L = zcCoins coin L := by
  simp only [Replay.Zc.coinsAt, zcCoins, hr]

/-- The same for the lincheck's coins (`lcCoins`). -/
theorem lcCoinsAt_any {resp : ℕ → Msg} {coin : ℕ → ℕ → _root_.Flock.F128} (hr : ∀ k, coinOf (resp k) = coin k)
    (L n : ℕ) : Replay.Lc.coinsAt resp L n = lcCoins coin L n := by
  simp only [Replay.Lc.coinsAt, lcCoins, hr]

section Vals

variable {mPts : ℕ} (Tz : ZkSession.TabZK 𝔽 mPts) (st : _root_.Flock.Stmt) {nE : ℕ} {v : Fin nE → 𝔽}
  {M : ℕ → _root_.Flock.F128} (hM : ∀ k, (Composed.msgAt v k).val = M k)
  {h : Array _root_.Flock.F128} {tr : FlockComplete.Trace}

include hM

/-- **The masked zerocheck proof** on pads `h` is `zcOf` on a view's masked values `v`, where these are the plain
zerocheck's messages plus their pads. -/
theorem zc_any {cs : Replay.Zc.Challenges}
    (r1ab : ∀ i < 64, M ((Composed.layOf Tz st).r1ab i) =
      (Replay.Zc.r1ab tr (st.m - 6) (cs.r st.m))[i]! + h[(Composed.layOf Tz st).r1ab i]!)
    (r1c : ∀ i < 64, M ((Composed.layOf Tz st).r1c i) =
      (Replay.Zc.r1c tr (st.m - 6) (cs.r st.m))[i]! + h[(Composed.layOf Tz st).r1c i]!)
    (ml0 : ∀ i < st.m - 6, M ((Composed.layOf Tz st).ml i 0) =
      (Replay.Zc.msg tr (st.m - 6) (cs.r st.m) cs.z cs.ρ i).1 + h[(Composed.layOf Tz st).ml i 0]!)
    (ml1 : ∀ i < st.m - 6, M ((Composed.layOf Tz st).ml i 1) =
      (Replay.Zc.msg tr (st.m - 6) (cs.r st.m) cs.z cs.ρ i).2 + h[(Composed.layOf Tz st).ml i 1]!)
    (fa : M (Composed.layOf Tz st).fa =
      (Replay.Zc.tab (st.m - 6) cs.z cs.ρ tr.az (st.m - 6))[0]! + h[(Composed.layOf Tz st).fa]!)
    (fb : M (Composed.layOf Tz st).fb =
      (Replay.Zc.tab (st.m - 6) cs.z cs.ρ tr.bz (st.m - 6))[0]! + h[(Composed.layOf Tz st).fb]!)
    (fc : M (Composed.layOf Tz st).fc =
      _root_.Flock.dot (_root_.Flock.lagrange _root_.Flock.nodesL _root_.Flock.den6Inv cs.z)
        (Replay.Zc.r1c tr (st.m - 6) (cs.r st.m)) + h[(Composed.layOf Tz st).fc]!) :
    Replay.ZcZ.proof (Composed.layOf Tz st) h st.m cs tr = Composed.zcOf Tz st v := by
  unfold Replay.ZcZ.proof Composed.zcOf
  congr 1
  · refine Array.ext (by simp [Replay.ZcZ.r1ab]) fun i h1 h2 => ?_
    have hi : i < 64 := by simpa [Replay.ZcZ.r1ab] using h1
    simp only [Replay.ZcZ.r1ab, Array.getElem_map, Array.getElem_range]
    rw [hM]
    exact (r1ab i hi).symm
  · refine Array.ext (by simp [Replay.ZcZ.r1c]) fun i h1 h2 => ?_
    have hi : i < 64 := by simpa [Replay.ZcZ.r1c] using h1
    simp only [Replay.ZcZ.r1c, Array.getElem_map, Array.getElem_range]
    rw [hM]
    exact (r1c i hi).symm
  · refine (arr_eq_pushes (by simp) fun k hk => ?_).symm
    rw [getElem!_pos _ k (by simpa using hk), Array.getElem_map, Array.getElem_range, hM, hM]
    exact Prod.ext (ml0 k hk) (ml1 k hk)
  · rw [hM]
    exact fa.symm
  · rw [hM]
    exact fb.symm
  · rw [hM]
    exact fc.symm

/-- **The masked lincheck rounds** `f` are `lcRoundsOf` on a view's masked values that are `f`'s. -/
theorem lcRounds_any {f : ℕ → _root_.Flock.F128 × _root_.Flock.F128}
    (lc0 : ∀ i < st.c.kLog - 6, M ((Composed.layOf Tz st).lc i 0) = (f i).1)
    (lc1 : ∀ i < st.c.kLog - 6, M ((Composed.layOf Tz st).lc i 1) = (f i).2) :
    Replay.pushes f (st.c.kLog - 6) = Composed.lcRoundsOf Tz st v := by
  refine (arr_eq_pushes (by simp [Composed.lcRoundsOf]) fun k hk => ?_).symm
  rw [Composed.lcRoundsOf, getElem!_pos _ k (by simpa using hk), Array.getElem_map, Array.getElem_range, hM, hM]
  exact Prod.ext (lc0 k hk) (lc1 k hk)

/-- **The masked `z_partial`** on pads `h` is `zPartialOf` on a view's masked values that are the plain one's plus
their pads. -/
theorem zp_any {zc : _root_.Flock.ZcOut} {cs : Replay.Lc.Challenges}
    (zp : ∀ i < 64, M ((Composed.layOf Tz st).zp i) =
      (Replay.Lc.zrT st.circuitFold st.m tr zc cs (st.circuitFold.kLog - 6))[i]! + h[(Composed.layOf Tz st).zp i]!) :
    Replay.LcZ.zp (Composed.layOf Tz st) h st.circuitFold st.m tr zc cs = Composed.zPartialOf Tz st v := by
  refine Array.ext (by simp [Replay.LcZ.zp, Composed.zPartialOf]) fun i h1 h2 => ?_
  have hi : i < 64 := by simpa [Replay.LcZ.zp] using h1
  simp only [Replay.LcZ.zp, Composed.zPartialOf, Array.getElem_map, Array.getElem_range]
  rw [hM]
  exact (zp i hi).symm

end Vals

/-- **A coin vector reads rep `r`'s PIOP coins from round `L` on**: the zerocheck's (`zcCoins`), then the lincheck's
(`lcCoins`) after its `3 + (m − 6)` rounds. -/
structure PiopReads {mPts : ℕ} (Tz : ZkSession.TabZK 𝔽 mPts) (st : _root_.Flock.Stmt)
    (cz : Composed.CoinsZK (Composed.RestOf Tz st)) (r : Fin 2) (coin : ℕ → ℕ → _root_.Flock.F128) (L : ℕ) : Prop where
  z : Composed.zcF Tz st cz r = (zcCoins coin L).z
  outer : Composed.rF Tz st cz r = (zcCoins coin L).r st.m
  rho : Composed.rhoF Tz st cz r = Replay.pushes (zcCoins coin L).ρ (st.m - 6)
  alpha : cz.rest.lcAlpha r = coin (L + (3 + (st.m - 6))) 0
  beta : cz.rest.lcBeta r = coin (L + (4 + (st.m - 6))) 0
  ts : Composed.tsF Tz st cz r =
    Replay.pushes (lcCoins coin (L + 3 + (st.m - 6)) (st.c.kLog - 6)).τ (st.c.kLog - 6)
  rPrime : cz.rest.rPrime r = coin (L + (5 + (st.m - 6) + (st.c.kLog - 6))) 0

/-- **The first five rows at any `ZkTab`, coins and first round**: a run of the shared phases that returns, begun at
round `L` and answered by coins the answers decode to, hands the inner proof constraints that begin with the replay's three
and the two ring-switch rows. They are `rowsOf`'s first five on masked values `v` and coins `cz`, where `cz` reads the
run's coins (`PiopReads`) and the run's masked proof is `v`'s. -/
theorem tauRep_any {t : _root_.Flock.Stmt} (z : ZkHidden.ZkTab t)
    (hmerk : t.merkle = _root_.Flock.MerkleScheme.hm96Sha512) {coin : ℕ → ℕ → _root_.Flock.F128} {n : ℕ}
    {resp : ℕ → Msg} (hresp : ∀ k, coinOf (resp k) = coin k) {rep : ℕ} {dom : ByteArray} {tr : FlockComplete.Trace}
    {tb : Array _root_.Flock.F128} {cm0 : Commit} {extras : Array _root_.Flock.Claim} {pads : PadsZk}
    {ic : InnerCommit} {extra lanePad : ℕ → ℕ → _root_.Flock.F128} {salt : ℕ → ℕ → ByteArray}
    {nonce : ℕ → ℕ → UInt64} {prior : Array (List _root_.Flock.F128)} {words : List ℕ} {L : ℕ} {l : Array Msg}
    (hl : l.size = L)
    {o : _root_.Flock.F128 × _root_.Flock.Proof × _root_.Flock.Zk.Level0Msgs × Array (String × _root_.Flock.Zk.Lin)}
    {t' : _root_.Flock.Transcript} {l' : Array Msg}
    (ho : ((SimInner.innerPre (asksCut coin n) hsE (_root_.Flock.Setup.ofCircuit t) z.sch z.tPad rep dom tr tb cm0
      extras pads ic extra lanePad salt nonce prior words).run (_root_.Flock.Transcript.init #[] dom)).go l =
        (.ok (o, t'), l'))
    {cz : Composed.CoinsZK (Composed.RestOf z.table t)} {r : Fin 2} (hcz : PiopReads z.table t cz r coin L)
    {nE nC : ℕ} {v : Fin nE → 𝔽} (sh : Fin nC → Fin 128 → 𝔽) (T' : FlockLevel3.GF256) (ρσ : 𝔽 × 𝔽)
    (hzc : Replay.ZcZ.proof (Composed.layOf z.table t) pads.h t.m (zcCoins coin L) tr = Composed.zcOf z.table t v)
    (hlc : ∀ full, t.circuitFold.fold ((lcCoins coin (L + 3 + (t.m - 6)) (t.c.kLog - 6)).ca 0)
        (_root_.Flock.skipWeights (Replay.Zc.out t.m (zcCoins coin L) tr).z)
        ((Replay.Zc.out t.m (zcCoins coin L) tr).rho.extract 0 (t.circuitFold.kLog - 6)) = .ok full →
      Replay.pushes (Replay.LcZ.msg (Composed.layOf z.table t) pads.h t.circuitFold t.m tr
          (Replay.Zc.out t.m (zcCoins coin L) tr) full (lcCoins coin (L + 3 + (t.m - 6)) (t.c.kLog - 6)))
        (t.circuitFold.kLog - 6) = Composed.lcRoundsOf z.table t v)
    (hzp : Replay.LcZ.zp (Composed.layOf z.table t) pads.h t.circuitFold t.m tr
        (Replay.Zc.out t.m (zcCoins coin L) tr) (lcCoins coin (L + 3 + (t.m - 6)) (t.c.kLog - 6)) =
      Composed.zPartialOf z.table t v) :
    5 ≤ o.2.2.2.size ∧ ∀ (k : ℕ) (hk : k < 5), (o.2.2.2[k]!).2.a.size = (Composed.layOf z.table t).len ∧
      ∀ i : Fin (nE + 4),
        fOf (o.2.2.2[k]!).2.a[i.val]! = (Composed.rowsOf z.table t cz r v sh T' ρσ ⟨k, by omega⟩).coef i := by
  have hrun' := innerPre_cutE hresp _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ l _ _ ho
  obtain ⟨h25, -⟩ := ZkExec.zk_schedule_seams _ _ _ _ z.hz
  have hm14 : 14 ≤ (_root_.Flock.Setup.ofCircuit t).m := by
    show 14 ≤ t.m
    omega
  have hmerk' : (_root_.Flock.Setup.ofCircuit t).merkle = _root_.Flock.MerkleScheme.hm96Sha512 := hmerk
  obtain ⟨full, lL, lg, zl, rec, tI, lI, rp, x', lgc, hfold, -, hlig, hre, hlgc, ho'⟩ :=
    FlockComplete.ZkTables.innerPre_split resp _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hm14 _ l hrun'
  rw [ho']
  rw [hmerk'] at hlig
  have hpre := (Replay.Rs.prefix_loop (i := 0) _ (Nat.zero_le _)).trans
    (Replay.rec_pre (JsonRT.ligeritoPZk_rec resp _ _ _ _ _ _ _ _ _ _ _ _ _ _ _) _ _ _ _ hlig)
  have hR := (Replay.Agrees.self tI.rounds 0).of_prefix hpre
  obtain ⟨hz, hr, hρ, hα, hβ, hτ, hr'⟩ :=
    Replay.replay_coins (_root_.Flock.Transcript.init #[] dom) rfl (_root_.Flock.Transcript.init tI.rounds dom) rfl hR
  have h3 := ZkExec.replay_cons_size _ _ _ _ hre
  obtain ⟨h0, h1, -, -⟩ := Composed.ZerocheckMasked.replay_zerocheck _ _ _ _ hm14 hre
  obtain ⟨combv, hcomb, h2, habv, -⟩ := Composed.Lincheck.replay_lincheck _ _ _ _ hm14 hre
  obtain ⟨-, -, hcv⟩ := Composed.RingSwitch.replay_values _ _ _ _ hre
  have hS : z.table.S = FlockSoundness.Refine.stmtOf t z.wf.1 (FlockSoundness.Refine.regionsOf t) := rfl
  have hlcc : ZkTables.lcCoinsR resp (_root_.Flock.Setup.ofCircuit t) l.size =
      lcCoins coin (L + 3 + (t.m - 6)) (t.c.kLog - 6) := by
    show Replay.Lc.coinsAt resp _ _ = _
    rw [lcCoinsAt_any hresp, hl]
    rfl
  have ez : Composed.ZerocheckMasked.zAt (_root_.Flock.Transcript.init tI.rounds dom) =
      Composed.zcF z.table t cz r := by
    rw [hz, coinsAt_any hresp, hl, hcz.z]
  have er : _root_.Flock.pinned ++ Composed.ZerocheckMasked.rOuterAt (_root_.Flock.Transcript.init tI.rounds dom) =
      Composed.rF z.table t cz r := by
    rw [hr, coinsAt_any hresp, hl, hcz.outer]
    rfl
  have eρ : Composed.ZerocheckMasked.rhoAt (_root_.Flock.Transcript.init tI.rounds dom)
      ((_root_.Flock.Setup.ofCircuit t).m - 6) = Composed.rhoF z.table t cz r := by
    rw [hcz.rho]
    exact Replay.rhoAt_eq _ _ _ fun k hk => by rw [hρ k hk, coinsAt_any hresp, hl]
  have eρ' : Composed.Lincheck.rhoOf (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Transcript.init tI.rounds dom) =
      Composed.rhoF z.table t cz r := by
    rw [hcz.rho]
    refine arr_eq_pushes (by simp [Composed.Lincheck.rhoOf]; rfl) fun k hk => ?_
    rw [Composed.Lincheck.rhoOf, getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, hρ k hk,
      coinsAt_any hresp, hl]
  have eα : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (3 + ((_root_.Flock.Setup.ofCircuit t).m - 6)) = cz.rest.lcAlpha r := by
    rw [hα, hlcc, hcz.alpha]
    show coin (L + 3 + (t.m - 6)) 0 = coin (L + (3 + (t.m - 6))) 0
    exact congrArg (fun q => coin q 0) (Nat.add_assoc _ _ _)
  have eβ : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (4 + ((_root_.Flock.Setup.ofCircuit t).m - 6)) = cz.rest.lcBeta r := by
    rw [hβ, hlcc, hcz.beta]
    show coin (L + 3 + (t.m - 6) + 1) 0 = coin (L + (4 + (t.m - 6))) 0
    exact congrArg (fun q => coin q 0) (by omega)
  have eτ : Composed.Lincheck.tsOf (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).kLog
      (_root_.Flock.Transcript.init tI.rounds dom) = Composed.tsF z.table t cz r := by
    rw [hcz.ts]
    refine arr_eq_pushes (by simp [Composed.Lincheck.tsOf]; rfl) fun k hk => ?_
    rw [Composed.Lincheck.tsOf, getElem!_pos _ k (by rw [Array.size_ofFn]; exact hk), Array.getElem_ofFn, hτ k hk, hlcc]
  have er' : Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom)
      (5 + ((_root_.Flock.Setup.ofCircuit t).m - 6) + ((_root_.Flock.Setup.ofCircuit t).kLog - 6)) =
      cz.rest.rPrime r := by
    refine hr'.trans ?_
    rw [hlcc, hcz.rPrime]
    show coin (L + 3 + (t.m - 6) + 2 + (t.c.kLog - 6)) 0 = coin (L + (5 + (t.m - 6) + (t.c.kLog - 6))) 0
    exact congrArg (fun q => coin q 0) (by omega)
  rw [eα, eβ, show Composed.Lincheck.coinAt (_root_.Flock.Transcript.init tI.rounds dom) 2 =
    Composed.ZerocheckMasked.zAt (_root_.Flock.Transcript.init tI.rounds dom) from rfl, ez, eρ', eτ] at hcomb
  have hcv' : combv = Composed.combvOf z.table t cz r := by
    have hkm := z.table.S.hk
    refine folded_unique z.table.S _ (Composed.modelFold z.table.S)
      (hS ▸ FlockSoundness.Refine.stmtOf_fold t z.wf.1 (FlockSoundness.Refine.regionsOf t))
      (Composed.modelFold_realizes _) _ _ _ _ _ _ _ (FlockSoundness.Refine.skipWeights_size _) ?_ hcomb rfl
    simp only [Composed.rhoF, Array.size_extract, Array.size_ofFn]
    show min (z.table.S.kLog - 6) (z.table.S.m - 6) - 0 = z.table.S.kLog - 6
    omega
  rw [hl] at hfold
  simp only [ZkTables.zcR, coinsAt_any hresp, hresp] at hfold
  set Ly := _root_.Flock.Zk.PadLayout.new (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).kLog
    z.sch.k0 with hLy
  set P := ZkTables.proofR resp (_root_.Flock.Setup.ofCircuit t) tr l.size z.sch Ly pads.h cm0 full extras
    (eraseL lg) with hP
  have hpz : P.zerocheck = Composed.zcOf z.table t v := by
    rw [hP]
    simp only [ZkTables.proofR]
    rw [coinsAt_any hresp, hl]
    exact hzc
  have hrd : P.lincheck.rounds = Composed.lcRoundsOf z.table t v := by
    rw [hP]
    simp only [ZkTables.proofR, Replay.LcZ.proof, ZkTables.zcR, ZkTables.lcCoinsR]
    rw [coinsAt_any hresp, lcCoinsAt_any hresp, hl]
    exact hlc full hfold
  have hzp' : P.lincheck.zPartial = Composed.zPartialOf z.table t v := by
    rw [hP]
    simp only [ZkTables.proofR, Replay.LcZ.proof, ZkTables.zcR, ZkTables.lcCoinsR]
    rw [coinsAt_any hresp, lcCoinsAt_any hresp, hl]
    exact hzp
  rw [hpz, ez] at h0
  rw [hpz, ez, er, eρ] at h1
  rw [hpz, hrd, hzp', eα, eβ, eτ, hcv'] at h2
  rw [hzp', er'] at habv
  rw [hpz] at hcv
  have hsz5 : ∀ B : Array (String × _root_.Flock.Zk.Lin), B.size = 2 → (rp.cons ++ B).size = 5 := fun B hB => by
    rw [Array.size_append, h3, hB]
  refine ⟨?_, fun k hk => ?_⟩
  · rw [Array.size_append, hsz5 _ rfl]
    omega
  rw [ZkExec.append_get!_left _ _ (lt_of_lt_of_eq hk (hsz5 _ rfl).symm)]
  interval_cases k
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h0]
    exact ⟨Composed.size_rowCEval_form _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h1]
    exact ⟨Composed.size_rowAB_form _ _ _ _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_left _ _ (by rw [h3]; omega), h2]
    show _ = Ly.len ∧ _
    exact ⟨by simp [Composed.Lincheck.lcFinal, Replay.lcRunning_size], fun i => rfl⟩
  · rw [ZkExec.append_get!_right _ _ (j := 0) (by rw [h3]) (by simp)]
    show (rp.abValue.addConst _).a.size = Ly.len ∧ ∀ i : Fin (nE + 4), fOf (rp.abValue.addConst _).a[i.val]! = _
    rw [addConst_a, habv]
    exact ⟨Composed.ZerocheckMasked.size_combo _ _ _, fun i => rfl⟩
  · rw [ZkExec.append_get!_right _ _ (j := 1) (by rw [h3]) (by simp)]
    show (rp.cValue.addConst _).a.size = Ly.len ∧ ∀ i : Fin (nE + 4), fOf (rp.cValue.addConst _).a[i.val]! = _
    rw [addConst_a, hcv]
    exact ⟨by simp [_root_.Flock.Zk.Lin.masked], fun i => rfl⟩

end AnyTable

/-! ## The deployed instance -/

/-- The view's masked message `k` of rep `r` is the cut source's (`cutV_viewsAt`). -/
theorem viewMasked (x : Msg) (c : Fin (refK x) → FlockDeploy.Coin) (w : Claims.Flock.Wit) (τ : UE.Tape)
    (j : Fin (jOf x)) (r : Fin 2) (k : ℕ) :
    (Composed.msgAt ((viewE x c w τ j).pre.2.1 r) k).val = ((srcE x c w τ j.val).rep r.val).masked k := by
  have hV := (RefSession.cutV_viewsAt (session (fun _ _ => 0) (tableData PE QE UE)) x c (wtOf PE x w) τ).trans
    (cutOf_eq (fun _ _ => 0) x c w τ)
  unfold srcE tabSrcCut
  rw [dite_eq_left j.isLt]
  show _ = (if hr : r.val < 2 then repSrcCut PE x (czExe PE x c) (cutE x c w τ) j ⟨r.val, hr⟩
    else default).masked k
  rw [dite_eq_left r.isLt]
  show _ = (if h : k < ((tabC PE x j).T (czExe PE x c j)).tab.nE then
      FlockLevel3.GF128.val ((cutE x c w τ j).masked r ⟨k, h⟩) else 0)
  rw [← hV]
  unfold Composed.msgAt
  split_ifs with h₁ h₂
  all_goals first | rfl | (exfalso; contradiction) | exact FlockLevel3.GF128.zero_eq

/-- The replay's zerocheck coins from slot `L` on, answered by `respOf c`, are `zcCoins` on `slotAt c`. -/
theorem coinsAt_respOf {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (L : ℕ) :
    Replay.Zc.coinsAt (respOf c) L = zcCoins (fun k i => slotAt c k i) L :=
  coinsAt_any (coinOf_respOf c) L

/-- The same for the lincheck's coins (`lcCoins`). -/
theorem lcCoinsAt_respOf {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) (L n : ℕ) :
    Replay.Lc.coinsAt (respOf c) L n = lcCoins (fun k i => slotAt c k i) L n :=
  lcCoinsAt_any (coinOf_respOf c) L n

/-- **The masked zerocheck proof** the prover sends is `zcOf` on the view's masked values. -/
theorem zc_eq {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w) (τ : UE.Tape)
    {s spec} (hsx : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (j : Fin (jOf x)) (r : Fin 2) :
    Replay.ZcZ.proof (layE x j) (padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h (stAt x j).m (zcE c j r)
        (trsE x w (UE.tapeZk τ))[j.val]! =
      Composed.zcOf (zkTab x j).table (stAt x j) ((viewE x c w τ j).pre.2.1 r) :=
  zc_any (zkTab x j).table (stAt x j) (viewMasked x c w τ j r) (fun _ hi => src_r1ab c hw τ hsx j r hi)
    (fun _ hi => src_r1c c hw τ hsx j r hi) (fun _ hi => src_ml0 c hw τ hsx j r hi)
    (fun _ hi => src_ml1 c hw τ hsx j r hi) (src_fa c hw τ hsx j r) (src_fb c hw τ hsx j r) (src_fc c hw τ hsx j r)

/-- **The masked lincheck rounds** are `lcRoundsOf` on the view, where the circuit's fold succeeds. -/
theorem lcRounds_eq {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w)
    (τ : UE.Tape) (j : Fin (jOf x)) (r : Fin 2) {full : Array _root_.Flock.F128}
    (hfold : (stAt x j).circuitFold.fold ((lcE c j r).ca 0)
      (_root_.Flock.skipWeights (Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).z)
      ((Replay.Zc.out (zkTab x j).table.S.m (zcE c j r) ((trsE x w (UE.tapeZk τ))[j.val]!)).rho.extract 0
        ((stAt x j).circuitFold.kLog - 6)) = .ok full) :
    Replay.pushes (Replay.LcZ.msg (layE x j) (padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h (stAt x j).circuitFold
        (stAt x j).m (trsE x w (UE.tapeZk τ))[j.val]!
        (Replay.Zc.out (stAt x j).m (zcE c j r) (trsE x w (UE.tapeZk τ))[j.val]!) full (lcE c j r))
      ((stAt x j).circuitFold.kLog - 6) =
    Composed.lcRoundsOf (zkTab x j).table (stAt x j) ((viewE x c w τ j).pre.2.1 r) :=
  lcRounds_any (zkTab x j).table (stAt x j) (viewMasked x c w τ j r) (fun _ hi => src_lc0 c hw τ j r hfold hi)
    (fun _ hi => src_lc1 c hw τ j r hfold hi)

/-- **The masked `z_partial`** is `zPartialOf` on the view. -/
theorem zp_eq {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {w : Claims.Flock.Wit} (hw : RZk x w)
    (τ : UE.Tape) (j : Fin (jOf x)) (r : Fin 2) :
    Replay.LcZ.zp (layE x j) (padsOf (UE.tapeZk τ) j.val r.val (layE x j)).h (stAt x j).circuitFold
        (stAt x j).m (trsE x w (UE.tapeZk τ))[j.val]!
        (Replay.Zc.out (stAt x j).m (zcE c j r) (trsE x w (UE.tapeZk τ))[j.val]!) (lcE c j r) =
      Composed.zPartialOf (zkTab x j).table (stAt x j) ((viewE x c w τ j).pre.2.1 r) :=
  zp_any (zkTab x j).table (stAt x j) (viewMasked x c w τ j r) (fun _ hi => src_zp c hw τ j r hi)

/-- `czExe` reads table `j`'s rep `r`'s PIOP coins from the rep's first round on. -/
theorem piopReads_czExe {x : Msg} (c : Fin (refK x) → FlockDeploy.Coin) {s spec}
    (hsx : FlockDeploy.setupOf true x = some (s, spec, stsOf x)) (j : Fin (jOf x)) (r : Fin 2) :
    PiopReads (zkTab x j).table (stAt x j) (czExe PE x c j) r (fun k i => slotAt c k i)
      (repBase x (2 * j.val + r.val)) where
  z := rfl
  outer := rF_czExe c hsx j r
  rho := rhoF_out c j r default
  alpha := rfl
  beta := rfl
  ts := tsF_lc c j r
  rPrime := rfl

/-- **`TauRep`**: at `InnerAt`, `cons`' first five rows are `rowsOf`'s, each of the layout's length (`tauRep_any` at
`czExe`'s coins, the view's masked messages and the session's masked proof). -/
theorem tauRep : TauRep := by
  intro x w τ c n j r cons L hA hn
  obtain ⟨hL, hw, hnr, s, spec, hsx, dom, cm0, ic, extras, hex, l, hl, o, t', l', hrun, rfl, -⟩ := hA
  have hj := lt_of_jOf j
  unfold innerPreE ioE at hrun
  rw [innerPadsE, innerLayE_eq, tabsOf_ofCircuit x j] at hrun
  obtain ⟨-, -, -, hall⟩ := FlockComplete.ZkTables.tables_of_setup hL.1 hsx
  rw [innerLayE_eq]
  exact tauRep_any (zkTab x j) (hall j.val hj).2.2 (coinOf_respOf c) hl hrun (piopReads_czExe c hsx j r) _ _ _
    (zc_eq c hw τ hsx j r) (fun _ hfold => lcRounds_eq c hw τ j r hfold) (zp_eq c hw τ j r)

/-- **`InnerTauVal` from level 0's lane rows.** -/
theorem innerTauVal_of_tauLig (hL : TauLig) : InnerTauVal := innerTauVal_of_rows tauRep hL

end Masked
end Claims.ZKMal
