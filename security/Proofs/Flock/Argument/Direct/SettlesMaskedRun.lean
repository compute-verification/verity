import Proofs.Flock.Argument.Direct.RepetitionRun
import Proofs.Flock.Argument.Complete.Built
import Proofs.Flock.Claims.Complete.ZkTables.Accepts
import Proofs.Flock.Claims.DeployReads
import evidence.Constructions.Flock.Prover.Sized
import evidence.Constructions.Flock.Verifier.Settle

/-!
# Masked Flock's final check accepts, and so does its repetition

For both verifiers: `settle_of_opening`, where the verifier's opening returns, its final check accepts at the state the
opening reached; `stateS`, a pure session that returned (`PS`) returned the same over `StateT`, the direct proof's
channel, with its walks up to the ring switch; `opens_fitted`, every level above 0 opens under fitted salts.

For masked Flock, at a table of the deployed completeness (`TableT`, `RepIn`): `masked_settles` proves `Settles`, from
the deployed opening's accept on the rounds the prover recorded (`ZkTables.view` at `L0.verifier`). `masked_rep_mirrors`
is `masked_repetition_accepts` with every premise discharged.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open FlockComplete
open Verity.Local (steps)
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Channel)
open Verity.Flock.Argument.Verifier (Variant sumcheckClaims ligeritoOf settle settleCheck levelZero demand Lanes lvl
  remaining)

/-! ## For both verifiers -/

section Common

theorem run_bind_ok {α β : Type} {x : TM α} {f : α → TM β} {u : Transcript} {r : β × Transcript}
    (h : (x >>= f) u = .ok r) : ∃ a u', x u = .ok (a, u') ∧ f a u' = .ok r := by
  cases e : x u with
  | error _ => rw [run_bind_error e] at h; cases h
  | ok p => exact ⟨p.1, p.2, rfl, by rwa [run_bind e] at h⟩

/-- **Where the verifier's opening returns, its final check accepts** at the state its run up to the check reached: the
check is pure. -/
theorem settle_of_opening {hide : Option Zk.Level0} {ms : MerkleScheme} {sch : _root_.Flock.Schedule} {T : F128}
    {cap : Array ByteArray} {P : LigeritoProof} {basisAt : Array F256 → Nat → Array F256} {t u : Transcript}
    {x : (Lanes × Array (Array F256)) × LState} {r : Zk.L0Rec × Transcript}
    (hto : openingTo hide ms sch T cap P t = .ok (x, u)) (h : Verifier.opening hide ms sch T cap P basisAt t = .ok r) :
    ∃ rec, (settle sch T P basisAt x.1.1 x.1.2).run x.2 = pure (rec, x.2) := by
  have e : Verifier.opening hide ms sch T cap P basisAt = openingTo hide ms sch T cap P >>= fun x =>
      (settle sch T P basisAt x.1.1 x.1.2).run x.2 >>= fun r => pure r.1 := by
    unfold Verifier.opening openingTo
    rw [body_eq]
    simp only [StateT.run_bind, map_eq_pure_bind, bind_assoc]
  rw [e, run_bind hto] at h
  obtain ⟨a, u', h, -⟩ := run_bind_ok h
  rw [Verifier.settle_eq] at h ⊢
  refine ⟨levelZero T P x.1.1 x.2, ?_⟩
  simp only [StateT.run_bind, StateT.run_get, pure_bind] at h ⊢
  cases hc : settleCheck sch P basisAt x.1.1.1 x.1.2 x.2 with
  | error _ => rw [hc] at h; cases h
  | ok _ => rfl

/-- **A pure session that returned, returned the same over `StateT`**, whose failure keeps no state. -/
def stateS : With.Sim PS (StateT (Array Hash.Msg) V) where
  R x y := ∀ l a l', x.go l = (.ok a, l') → y.run l = .ok (a, l')
  pure a l b l' h := by cases h; rfl
  bind {α β x y f g} hxy hfg l b l' h := by
    rw [FlockComplete.go_bind] at h
    rcases e : x.go l with ⟨_ | a, l₁⟩
    · rw [e] at h; cases h
    · rw [e] at h
      rw [StateT.run_bind, hxy l a l₁ e]
      exact hfg a l₁ b l' h
  throw e l b l' h := by cases h
  lift v l b l' h := by
    cases v with
    | error _ => cases h
    | ok a => cases h; rfl

/-- The pure session's sends (`asksS`) over `StateT`. -/
def asksT (resp : ℕ → Hash.Msg) : Channel (Array Hash.Msg) where
  link rootB publics := do
    let l ← get
    set (l.push (FlockDeploy.linkBody rootB.toList publics.toList))
    pure (coinOf (resp l.size))
  round c := do
    let l ← get
    set (l.push (Claims.toMsg c))
    pure (coinOf (resp l.size))

variable (resp : ℕ → Hash.Msg)

theorem stateS_round (c : ByteArray) : stateS.R ((asksS resp).round c) ((asksT resp).round c) := by
  intro l a l' h
  cases h
  rfl

theorem stateS_hashes (h : ByteArray → ByteArray) : stateS.Hashes (Hashes.ofSha512 h) (Hashes.ofSha512 h) where
  sha512 _ := stateS.pure _
  sha256 _ := stateS.pure _
  blake3 _ := stateS.pure _
  blake3Keyed _ _ := stateS.pure _

open With

theorem squeezeP_state (kind : UInt8) (n : ℕ) :
    (stateS.st Transcript).R (squeezeP (asksS resp) kind n) (squeezeP (asksT resp) kind n) := by
  intro t
  unfold squeezeP
  sim_walk [stateS_round resp]

theorem sampleP_state : (stateS.st Transcript).R (sampleP (asksS resp)) (sampleP (asksT resp)) := by
  unfold sampleP
  sim_walk [squeezeP_state resp]

theorem sampleKP_state : (stateS.st Transcript).R (sampleKP (asksS resp)) (sampleKP (asksT resp)) := by
  unfold sampleKP
  sim_walk [squeezeP_state resp]

theorem ringSwitchP_state (tr : Trace) (claims : Array Claim) :
    (stateS.st Transcript).R (ringSwitchP (asksS resp) tr claims) (ringSwitchP (asksT resp) tr claims) := by
  unfold ringSwitchP sampleVecP
  sim_walk [squeezeP_state resp]

theorem commitP_state (h : ByteArray → ByteArray) (ms : MerkleScheme) (lv : Level) (g : Array F128)
    (salt : ℕ → ByteArray) :
    stateS.R (commitP (Hashes.ofSha512 h) ms lv g salt) (commitP (Hashes.ofSha512 h) ms lv g salt) := by
  have ho := opsWith_sim stateS (stateS_hashes h) ms
  unfold commitP
  sim_walk [ho.leaf, ho.node]

theorem liftT_state {α : Type} {x : TMW PS α} {y : TMW (StateT (Array Hash.Msg) V) α}
    (h : (stateS.st Transcript).R x y) : ((stateS.st Transcript).st LigState).R (liftT x) (liftT y) :=
  Sim.lift_st _ h

theorem sendMsg_state (m : F256 × F256) :
    ((stateS.st Transcript).st LigState).R (sendMsg m : LP PS Unit) (sendMsg m) := by
  unfold sendMsg
  sim_walk [liftT_state]

theorem powP_state (nonce : ℕ → ℕ → UInt64) (kind : ℕ) :
    ((stateS.st Transcript).st LigState).R (powP nonce kind : LP PS Unit) (powP nonce kind) := by
  unfold powP
  sim_walk [liftT_state]

theorem challengeP_state (split : Bool) :
    ((stateS.st Transcript).st LigState).R (challengeP (asksS resp) split) (challengeP (asksT resp) split) := by
  unfold challengeP
  sim_walk [liftT_state, sampleKP_state resp, sendMsg_state]

theorem oodIntroP_state (nonce : ℕ → ℕ → UInt64) (g : Array F128) (dim : ℕ) :
    ((stateS.st Transcript).st LigState).R (oodIntroP (asksS resp) nonce g dim) (oodIntroP (asksT resp) nonce g dim) := by
  unfold oodIntroP sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, sampleP_state resp, sendMsg_state, powP_state]

theorem queryP_state (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme) (lv : Level) (cm : Commit) :
    ((stateS.st Transcript).st LigState).R (queryP (asksS resp) nonce ms lv cm) (queryP (asksT resp) nonce ms lv cm) := by
  unfold queryP sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, powP_state]

/-- **Every level above 0 opens under fitted salts**, at a scheme's sizes, where each level's cap and positions fit its
codeword. A level past the schedule's has no query. -/
theorem opens_fitted (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (sized : Prover.Sized ms)
    (fits : ∀ b < sch.levels.size, (lvl sch b).cap ≤ (lvl sch b).d)
    (inside : ∀ b < sch.levels.size, ∀ coins, ∀ q ∈ positions (lvl sch b) coins, q < 2 ^ (lvl sch b).d)
    (salt : ℕ → ℕ → ByteArray) : Opens ms sch (Prover.fitted ms sch salt) := by
  intro b _ g coins
  by_cases hb : b < sch.levels.size
  · refine Prover.check_accepts sized (fits b hb) _ _ _ (Verifier.positions_size _ coins) (fun j hj => ?_)
      (Prover.codeword_wide (lvl sch b) g) fun q hq => ?_
    · have hj' : j < (positions (lvl sch b) coins).size := by rw [Verifier.positions_size]; exact hj
      rw [getElem!_pos _ j hj']
      exact inside b hb coins _ (Array.getElem_mem hj')
    · unfold Prover.fitted
      rw [getElem!_pos _ b (by simpa using hb)]
      simp only [Array.getElem_map, Array.getElem_range]
      rw [getElem!_pos _ q (by simpa using hq)]
      simp only [Array.getElem_map, Array.getElem_range]
      exact Replay.Lg.fitBytes_size' _ _
  · have e : lvl sch b = default := by
      unfold lvl
      simp [Array.getD, hb]
    rw [e]
    have hp : positions (default : Level) coins = #[] := by
      apply Array.eq_empty_of_size_eq_zero
      rw [Verifier.positions_size]
      rfl
    rw [hp]
    set cap := (Prover.commitTo ms default (Prover.fitted ms sch salt)[b]! g).cap with hcap
    have hs : cap.size = 1 := by
      show (Prover.leafLayer ms 1 _ _).size = 1
      simp [Prover.leafLayer]
    have hw : cap.any (·.size != ms.digestLen) = false := Prover.none_wrong _ _ fun i hi =>
      Prover.layerAt_width sized 0 _ _ 0 (by rw [hs] at hi; simpa using hi)
    show merkleCheck ms cap 0 0 #[] #[] #[] #[] 1 = .ok ()
    unfold merkleCheck
    rw [hw]
    simp [hs, saltCount]
    rfl

end Common

/-! ## Masked Flock -/

section Masked

open With

theorem zerocheckPZk_state (resp : ℕ → Hash.Msg) (m : ℕ) (digest cap root : ByteArray) (lay : Zk.PadLayout)
    (h : Array F128) (tr : Trace) :
    (stateS.st Transcript).R (zerocheckPZk (asksS resp) m digest cap root lay h tr)
      (zerocheckPZk (asksT resp) m digest cap root lay h tr) := by
  unfold zerocheckPZk sampleVecP
  sim_walk [squeezeP_state resp, sampleP_state resp]

theorem lincheckPZk_state (resp : ℕ → Hash.Msg) (c : CircuitFold) (m : ℕ) (lay : Zk.PadLayout) (h : Array F128)
    (tr : Trace) (zc : ZcOut) :
    (stateS.st Transcript).R (lincheckPZk (asksS resp) c m lay h tr zc) (lincheckPZk (asksT resp) c m lay h tr zc) := by
  unfold lincheckPZk
  sim_walk [sampleP_state resp]

theorem ligeritoPZk_state (resp : ℕ → Hash.Msg) (h : ByteArray → ByteArray) (ms : MerkleScheme)
    (sch : _root_.Flock.Schedule) (T : F128) (cm0 : Commit) (t b : Array F128) (lay : Zk.PadLayout) (hp : Array F128)
    (rep tPad : ℕ) (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64) :
    (stateS.st Transcript).R
      (ligeritoPZk (asksS resp) (Hashes.ofSha512 h) ms sch T cm0 t b lay hp rep tPad extra lanePad salt nonce)
      (ligeritoPZk (asksT resp) (Hashes.ofSha512 h) ms sch T cm0 t b lay hp rep tPad extra lanePad salt nonce) := by
  unfold ligeritoPZk sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, sampleP_state resp, sampleKP_state resp, sendMsg_state, powP_state,
    challengeP_state resp, oodIntroP_state resp, queryP_state resp, commitP_state h]

theorem innerP_state (resp : ℕ → Hash.Msg) (h : ByteArray → ByteArray) (lay : Zk.PadLayout) (p : PadsZk)
    (ic : InnerCommit) (finalC : F128) (cons : Array (String × Zk.Lin)) :
    (stateS.st Transcript).R (innerP (asksS resp) (Hashes.ofSha512 h) lay p ic finalC cons)
      (innerP (asksT resp) (Hashes.ofSha512 h) lay p ic finalC cons) := by
  have hh := stateS_hashes h
  unfold innerP sampleVecP
  sim_walk [sampleP_state resp, squeezeP_state resp, zk_tauCommitmentWith_sim stateS hh]

/-- **A masked repetition that returned in the pure session returned the same over the direct proof's channel.** -/
theorem repPZk_state (resp : ℕ → Hash.Msg) (h : ByteArray → ByteArray) (st : Setup) (sch : _root_.Flock.Schedule)
    (tPad rep : ℕ) (dom : ByteArray) (tr : Trace) (t : Array F128) (cm0 : Commit) (extras : Array Claim)
    (pads : PadsZk) (ic : InnerCommit) (extra lanePad : ℕ → ℕ → F128) (salt : ℕ → ℕ → ByteArray)
    (nonce : ℕ → ℕ → UInt64) (prior : Array (List F128)) (words : List ℕ) :
    (stateS.st Transcript).R
      (repPZk (asksS resp) (Hashes.ofSha512 h) st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce
        prior words)
      (repPZk (asksT resp) (Hashes.ofSha512 h) st sch tPad rep dom tr t cm0 extras pads ic extra lanePad salt nonce
        prior words) := by
  unfold repPZk rankCheckP
  sim_walk [zerocheckPZk_state resp, lincheckPZk_state resp, ringSwitchP_state resp, ligeritoPZk_state resp h,
    innerP_state resp h]

end Masked

section Table

open FlockDeploy
open FlockComplete.ZkTables FlockComplete.JsonRT FlockComplete.Replay FlockSoundness FlockSoundness.Refine

variable {st : _root_.Flock.Stmt} {tr : Trace} {ω : TapeZk} {d : ByteArray} {k : ℕ} {r : Fin k → Coin}
  {v : _root_.Flock.Schedule × ℕ} {cm : Commit} {pts : Array (Array F128)} {e : Array Claim} {rep : ℕ}
  {ic : InnerCommit} {prior : Array (List F128)} {ws : List ℕ} {l l' : Array Hash.Msg} {p : Zk.ZkProof}
  {t' : Transcript}

/-- Rounds agree with themselves. -/
theorem agrees_self {R : Array Round} : Agrees R R 0 := fun j hj _ =>
  ⟨R[j], by simp [hj], rfl, rfl, rfl⟩

theorem std_sha512 : (Hashes.ofSha512 (Claims.hOf sha512) : Hashes V) = With.std := by
  rw [hOf_sha512]

/-- **Masked Flock's final check accepts on what a returned repetition recorded**, from the premises of the deployed
completeness on the table and the repetition alone: at the state the verifier's run reaches, the opening returns
(`view`), and so its final check accepted (`settle_of_opening`). -/
theorem masked_settles (hT : TableT st tr) (hin : RepIn sha512 st tr ω 0 v cm pts e rep ic) (hrep : rep < 2)
    (hgo : (repT sha512 r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    Settles Verifier.masked (Setup.ofCircuit st) v rep e p (Transcript.init #[] d) t' := by
  intro x u h
  have hms : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  obtain ⟨red, u₁, h₁, h⟩ := run_bind_ok h
  obtain ⟨sw, u₂, h₂, h⟩ := run_bind_ok h
  obtain ⟨y, u₃, h₃, h⟩ := run_bind_ok h
  cases h
  have hq : (Zk.replayWith (Hashes.ofSha512 (Claims.hOf sha512) : Hashes V) (Setup.ofCircuit st)
      (Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0) p.proof p.inner.root).run
      (Transcript.init t'.rounds d) = .ok (red.replayed (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog, u₁) := by
    rw [std_sha512, With.zk_replayWith_std, Verifier.masked_sumchecks, StateT.run_map]
    exact congrArg (Functor.map _) h₁
  obtain ⟨rec, tI, lI, rp, lgc, hop, -⟩ := ZkTables.view L0.verifier out64_sha512 st tr hT ω 0 d r v cm pts e rep ic hin hrep
    prior ws l p t' l' hgo t'.rounds agrees_self _ hq (sw, u₂) (by
      rw [std_sha512, With.ringSwitchWith_std]
      exact h₂)
  rw [std_sha512, With.zk_ligeritoWith_std _ (by rw [hms]; exact named_hm96), Verifier.masked_opening] at hop
  exact settle_of_opening h₃ hop

/-- **The honest reduce phase over the direct proof's channel, in closed form** at the replies' coins, where the circuit
fold returned `full`. -/
theorem reduce_closed (resp : ℕ → Hash.Msg) (st : Setup) (hm : 14 ≤ st.m) (lay : Zk.PadLayout) (h : Array F128)
    (cap root : ByteArray) (tr : Trace) (s : Transcript) (l : Array Hash.Msg) {full : Array F128}
    (hfold : st.fold.fold (coinOf (resp (l.size + 3 + (st.m - 6))) 0) (skipWeights (zcR resp st tr l.size).z)
      ((zcR resp st tr l.size).rho.extract 0 (st.fold.kLog - 6)) = .ok full)
    {red : Prover.Reduced} {u : Transcript} {c : Array Hash.Msg}
    (hrun : Verity.Local.go (Prover.reduce (asksT resp) (Prover.behind lay h) (Verifier.maskedReducing st) (some root) cap
      tr) (s, l) = .ok ((red, u), c)) :
    red.zc = zcR resp st tr l.size ∧ red.lc = lcR resp st tr l.size := by
  rw [← FlockArgument.Prover.maskedPhase_eq] at hrun
  unfold FlockArgument.Prover.maskedPhase at hrun
  obtain ⟨l₁, hl₁, hz⟩ := zerocheckPZk_go resp hm st.digest cap root lay h tr s l
  obtain ⟨z, e₁, hrun⟩ := go_bind_ok hrun
  obtain rfl := Except.ok.inj (e₁.symm.trans (zerocheckPZk_state resp st.m st.digest cap root lay h tr s l _ _ hz))
  obtain ⟨z, e₂, hrun⟩ := go_bind_ok hrun
  rw [← hl₁] at hfold
  obtain ⟨l₂, -, hlc⟩ := lincheckPZk_go resp st.fold st.m lay h tr (zcR resp st tr l.size) full
    (ZcZ.tEnd lay h st.m st.digest cap root (Zc.coinsAt resp l.size) tr s) l₁ hfold
  obtain rfl := Except.ok.inj (e₂.symm.trans (lincheckPZk_state resp st.fold st.m lay h tr _ _ _ _ _ hlc))
  obtain ⟨rfl, -, -⟩ := go_pure_ok hrun
  unfold lcR lcCoinsR
  rw [← hl₁]
  exact ⟨rfl, rfl⟩

set_option maxHeartbeats 1000000 in
/-- **The verifier's masked repetition accepts what a returned honest repetition recorded**: `masked_repetition_accepts`
at the deployed session's repetition (`repT`), its every premise from a table of the deployed completeness, the
repetition's inputs, and good coins. -/
theorem masked_rep_mirrors (hT : TableT st tr) (hin : RepIn sha512 st tr ω 0 v cm pts e rep ic) (hx : e.size ≤ 2048)
    (hrep : rep < 2) (hco : CoinsT st v e r l.size)
    (hgo : (repT sha512 r st tr ω 0 d v cm e rep ic prior ws).go l = (.ok (p, t'), l')) :
    Mirrors (repRun Verifier.masked (Setup.ofCircuit st) v rep e p) (Transcript.init #[] d) () t' := by
  have h25 := hT.1
  have h35 := hT.2.1
  have hms : (Setup.ofCircuit st).merkle = MerkleScheme.hm96Sha512 := hT.2.2.1
  have hm14 : 14 ≤ (Setup.ofCircuit st).m := by show 14 ≤ st.m; omega
  have hsettles := masked_settles hT hin hrep hgo
  obtain ⟨w, hwf, hrw, hmat, hsat, htr, hR1, -⟩ := hT.model
  obtain ⟨hzb, hab, hbb⟩ := trace_bits st hwf hmat w
  rw [← htr] at hzb hab hbb
  obtain ⟨hn, hk0, hL, hsd, -, hseam, -, -, -, -, hcapd, hext⟩ := L0.zkSch_facts h25 h35 hin.schedule
  have hN : v.1.n = st.m - 7 := zkSchedule_n hin.schedule
  have hrem : ∀ i < v.1.levels.size - 1, remaining v.1 i = v.1.n - v.1.k0 - 3 * i + 1 := by
    intro i hi
    induction i with
    | zero => rfl
    | succ i ih => rw [remaining, ih (by omega)]; omega
  have hinside : ∀ b < v.1.levels.size, ∀ coins, ∀ q ∈ positions (lvl v.1 b) coins, q < 2 ^ (lvl v.1 b).d :=
    fun b hb coins => Lg.positions_lt_d (hseam b hb) coins
  set resp : ℕ → Hash.Msg := fun j => (Claims.coinSeq r j).bytes with hresp
  set lay := Zk.PadLayout.new (Setup.ofCircuit st).m (Setup.ofCircuit st).kLog v.1.k0 with hlay
  -- the two commitments
  have hic : ic = Prover.padsCommitted (padsOf ω 0 rep lay) (ω.innerSalt 0 rep) := by
    have h := hin.innerCommit
    rw [hOf_sha512, FlockArgument.Prover.innerCommitP_eq] at h
    exact (Except.ok.inj h).symm
  have hcm : cm = Prover.committed MerkleScheme.hm96Sha512 (lvl v.1 0).cap (lvl v.1 0).d
      (encodeRowsZk (lvl v.1 0) v.2 (packed tr (Setup.ofCircuit st).m) (ω.extra 0) (ω.lanePad 0))
      ((Array.range (2 ^ (lvl v.1 0).d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (ω.salt 0 0 0 q)) := by
    have h := hin.commit
    rw [hms, hOf_sha512] at h
    unfold commitPZk at h
    rw [Prover.commitRowsP_eq _ _ _ _ _ (fun _ _ => rfl) fun _ _ => rfl] at h
    exact (Except.ok.inj h).symm
  -- the repetition's shapes
  have hshaped := shapeRest sha512 L0.proverShape out64_sha512 st tr hT ω 0 d r v cm pts e rep ic hin hx prior ws l (p, t')
    l' hgo
  have hgo' := hgo
  unfold repT at hgo'
  obtain ⟨full, lL, lg, zl, rec, tI, lI, rp, x, lgc, hfold, -, hlg, -, -, -, -, hzl⟩ :=
    repPZk_split resp (Claims.hOf sha512) (Setup.ofCircuit st) v.1 v.2 rep d tr _ cm e _ ic (ω.extra 0) (ω.lanePad 0)
      (ω.salt 0 rep) (ω.nonce 0 rep) prior ws hm14 _ l hgo'
  have hyb : p.level0.ybar.size = v.2 := by
    have hcm0 := hin.commit
    rw [hms] at hcm0 hlg
    rw [hzl]
    exact (L0.proverShape (Setup.ofCircuit st).wideLeaf _ (Claims.hOf sha512) (Setup.ofCircuit st).m v
      { m := 0, kLog := 0, claims := 0, sched := v.1, hashLen := MerkleScheme.hm96Sha512.digestLen,
        saltLen := if MerkleScheme.hm96Sha512.saltBytes = 0 then none else some MerkleScheme.hm96Sha512.saltBytes }
      _ cm _ _ _ _ rep (ω.extra 0) (ω.lanePad 0) (ω.salt 0 0 0) (ω.salt 0 rep) (ω.nonce 0 rep) _ tI lL lI lg zl rec
      (hOf_size out64_sha512) h25 h35 hin.schedule rfl rfl rfl (by simp [packed, hN]; rfl)
      (by simp [basisVals, hN]; rfl) hcm0 hlg).2
  -- the run over the direct proof's channel
  have hrun := repPZk_state resp (Claims.hOf sha512) (Setup.ofCircuit st) v.1 v.2 rep d tr
    (packed tr (Setup.ofCircuit st).m) cm e (padsOf ω 0 rep lay) ic (ω.extra 0) (ω.lanePad 0) (ω.salt 0 rep)
    (ω.nonce 0 rep) prior ws (Transcript.init #[] d) l _ _ hgo'
  rw [hOf_sha512, hic] at hrun
  refine masked_repetition_accepts (asksT resp) (s := (Transcript.init #[] d, l)) (Setup.ofCircuit st) v.1
    (by rw [hms]; exact named_hm96) ⟨lay, (padsOf ω 0 rep lay).h, rep, v.2, ω.extra 0, ω.lanePad 0⟩ d
    (padsOf ω 0 rep lay) (ω.innerSalt 0 rep) tr (packed tr (Setup.ofCircuit st).m) cm e (ω.salt 0 rep) (ω.nonce 0 rep)
    prior ws v.2 rep rfl rfl ⟨padsOf_symbols .., by simp [padsOf], padsOf_size .., padsOf_mu_size ..,
      padsOf_tauSalt_size ..⟩ (padsOf_hab ..) le_rfl le_rfl hm14 rfl hR1 (stmtOf st hwf (regionsOf st))
    (stmtOf_fold st hwf _) (fun α β lw ρ ts v h => ⟨_, FlockLevel3.folded_ok st α β lw ρ ts v h⟩) rfl
    (Readable.zOf 1 w 0 st.m) hsat.2.1 hzb hab hbb hk0 hL (fun i hi => by rw [hrem i hi]; omega)
    (fun i hi => by rw [hrem i (by omega)]; omega) (opens_fitted _ _ (by rw [hms]; exact Prover.sized_hm96) hcapd
      hinside _) (fun coins => ?_) rfl hrun (fun red u c₀ hred => ?_) ?_ ?_ hsettles
  · rw [hcm, hms]
    refine Prover.check_accepts Prover.sized_hm96 (hcapd 0 (by omega)) _ _ _ (Verifier.positions_size _ coins)
      (fun j hj => ?_) (fun q hq => encodeRowsZk_size _ _ _ _ _ hq) fun q hq => ?_
    · have hj' : j < (positions (lvl v.1 0) coins).size := by rw [Verifier.positions_size]; exact hj
      rw [getElem!_pos _ j hj']
      exact hinside 0 (by omega) coins _ (Array.getElem_mem hj')
    · rw [getElem!_pos _ q (by rw [Array.size_map, Array.size_range]; exact hq)]
      simp only [Array.getElem_map, Array.getElem_range]
      exact Replay.Lg.fitBytes_size' _ _
  · obtain ⟨hzc, hlc⟩ := reduce_closed resp (Setup.ofCircuit st) hm14 lay _ _ _ tr _ l hfold hred
    constructor
    · intro k _
      rw [hzc]
      refine FlockSoundness.Discharge.Composed.Zerocheck.pinned_append_ne_one _ (fun k hk => ?_) k
      rw [Array.size_map, Array.size_range] at hk
      rw [FlockSoundness.Discharge.Composed.Zerocheck.get_map_range _ hk]
      show coinOf (Claims.coinSeq r (l.size + 1)).bytes k ≠ 1
      rw [coinOf_bytes]
      exact hco.2.1 k hk
    · have hex : val (st.extraClaims pts) = e := by
        have h : st.extraClaims pts = .ok e := hin.extra
        rw [h]
        rfl
      have key := claims_switch st hwf hrw (by omega) _ hsat tr hzb (Zc.coinsAt resp l.size)
        (lcCoinsR resp (Setup.ofCircuit st) l.size) pts fun a ha => hin.points a (Array.mem_toList_iff.1 ha)
      rw [hex] at key
      unfold Prover.claimsOf
      rw [hzc, hlc]
      exact key
  · have hr : rep < Zk.EXTRA_LANES / 2 := by unfold Zk.EXTRA_LANES; omega
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]
    exact ⟨hyb, hr⟩
  · obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, -, hyr, -⟩ := hshaped
    rw [hyr, hrem _ (by omega)]
    show 2 ^ (v.1.ext + 1) = _
    congr 1
    omega

end Table

end FlockArgument.Direct
