import Proofs.Constructions.Flock.Direct.Session
import Proofs.Constructions.Flock.Complete.Replay
import Proofs.Constructions.Flock.Verifier

/-!
# Flock's final check accepts, and so does its repetition

For Flock, on the honest session of a built setting (`Built`): `plain_settles` proves `Settles`, from the deployed
phases' accept on the rounds the prover recorded (`zc_run`, `lc_run`, `sw_run`, `lg_run`). `repP_state` carries the
honest repetition to the direct proof's channel, and `plain_rep_mirrors` is `plain_repetition_accepts` there with every
premise discharged.
-/

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open FlockComplete
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Channel)
open Verity.Flock.Argument.Verifier (Variant sumcheckClaims ligeritoOf settle Lanes lvl remaining)

section Plain

open With

variable (resp : ℕ → Hash.Msg)

theorem zerocheckP_state (m : ℕ) (digest cap : ByteArray) (tr : Trace) :
    (stateS.st Transcript).R (zerocheckP (asksS resp) m digest cap tr) (zerocheckP (asksT resp) m digest cap tr) := by
  unfold zerocheckP sampleVecP
  sim_walk [squeezeP_state resp, sampleP_state resp]

theorem lincheckP_state (c : CircuitFold) (m : ℕ) (tr : Trace) (zc : ZcOut) :
    (stateS.st Transcript).R (lincheckP (asksS resp) c m tr zc) (lincheckP (asksT resp) c m tr zc) := by
  unfold lincheckP
  sim_walk [sampleP_state resp]

theorem ligeritoP_state (h : ByteArray → ByteArray) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128)
    (cm0 : Commit) (t b : Array F128) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64) :
    (stateS.st Transcript).R (ligeritoP (asksS resp) (Hashes.ofSha512 h) ms sch T cm0 t b salt nonce)
      (ligeritoP (asksT resp) (Hashes.ofSha512 h) ms sch T cm0 t b salt nonce) := by
  unfold ligeritoP sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, sampleP_state resp, sampleKP_state resp, sendMsg_state, powP_state,
    challengeP_state resp, oodIntroP_state resp, queryP_state resp, commitP_state h]

/-- **A repetition that returned in the pure session returned the same over the direct proof's channel.** -/
theorem repP_state (h : ByteArray → ByteArray) (st : Setup) (sch : _root_.Flock.Schedule) (tr : Trace) (t : Array F128)
    (cm0 : Commit) (extras : Array Claim) (salt : ℕ → ℕ → ByteArray) (nonce : ℕ → ℕ → UInt64) :
    (stateS.st Transcript).R (repP (asksS resp) (Hashes.ofSha512 h) st sch tr t cm0 extras salt nonce)
      (repP (asksT resp) (Hashes.ofSha512 h) st sch tr t cm0 extras salt nonce) := by
  unfold repP
  sim_walk [zerocheckP_state resp, lincheckP_state resp, ringSwitchP_state resp, ligeritoP_state resp h]

end Plain

section Session

open FlockComplete.Replay FlockSoundness FlockSoundness.Refine

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- **Flock's final check accepts on what the honest repetition recorded**: at the state the verifier's run reaches on
the prover's rounds, the deployed phases return (`zc_run`, `lc_run`, `sw_run`, `lg_run`), so its opening returns and its
final check accepted (`settle_of_opening`). -/
theorem plain_settles (B : Built s t) {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {ω : Live s}
    (hω : ¬ outerOne s t ω) {r : ℕ} (hr : r < 2) {t' : Transcript} (ht' : t'.rounds = honestRounds s t w ρ ω r) :
    Settles Verifier.plain (_root_.Flock.Setup.ofCircuit t) (levelsOf t, 0) r (honestExtras s t ω)
      (honestProof s t w ρ ω r) (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) t' := by
  intro x u h
  have hR : Agrees t'.rounds (honestRounds s t w ρ ω r) 0 := by rw [ht']; exact agrees_self
  obtain ⟨red, u₁, h₁, h⟩ := run_bind_ok h
  obtain ⟨sw, u₂, h₂, h⟩ := run_bind_ok h
  obtain ⟨y, u₃, h₃, h⟩ := run_bind_ok h
  cases h
  have hz := zc_run B w ρ ω r hw hω hr hR
  have hl := lc_run B w ρ ω r hw hω hr hR
  rw [With.bindAndZerocheckWith_std] at hz
  rw [With.lincheckWith_std] at hl
  have hz' : _root_.Flock.bindAndZerocheck t.m (_root_.Flock.Setup.ofCircuit t).digest
      (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck
      (_root_.Flock.Transcript.init t'.rounds (s.spec.domain s.spec.tables[0]! r).toUTF8) = _ := hz
  have hl' : _root_.Flock.lincheck (_root_.Flock.Setup.ofCircuit t).fold (zcOutOf s t w ρ ω r)
      (honestProof s t w ρ ω r).lincheck ⟨t'.rounds, (zcEnd s t w ρ ω r).k, (zcEnd s t w ρ ω r).pending⟩ = _ := hl
  have hd : (do
      let zc ← _root_.Flock.bindAndZerocheck (_root_.Flock.Setup.ofCircuit t).m (_root_.Flock.Setup.ofCircuit t).digest
        ((honestProof s t w ρ ω r).cap.foldl (· ++ ·) ByteArray.empty) (honestProof s t w ρ ω r).zerocheck
      let lc ← _root_.Flock.lincheck (_root_.Flock.Setup.ofCircuit t).fold zc (honestProof s t w ρ ω r).lincheck
      return (zc, lc) : TM (ZcOut × LcOut)) (view t'.rounds (_root_.Flock.Transcript.init #[]
        (s.spec.domain s.spec.tables[0]! r).toUTF8)) =
      .ok ((zcOutOf s t w ρ ω r, lcOutOf s t w ρ ω r), ⟨t'.rounds, (lcEnd s t w ρ ω r).k, (lcEnd s t w ρ ω r).pending⟩) := by
    change (_root_.Flock.bindAndZerocheck t.m (_root_.Flock.Setup.ofCircuit t).digest
      (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck >>= fun zc => do
        let lc ← _root_.Flock.lincheck (_root_.Flock.Setup.ofCircuit t).fold zc (honestProof s t w ρ ω r).lincheck
        return (zc, lc)) (_root_.Flock.Transcript.init t'.rounds (s.spec.domain s.spec.tables[0]! r).toUTF8) = _
    rw [run_bind hz', run_bind hl']
    rfl
  change Verifier.sumchecks Verifier.clear (Verifier.plainReducing (_root_.Flock.Setup.ofCircuit t)) none
    (honestProof s t w ρ ω r) _ = _ at h₁
  rw [FlockArgument.plain_sumchecks, map_eq_pure_bind, run_bind h₁] at hd
  obtain ⟨hred, rfl⟩ := Prod.mk.inj (Except.ok.inj hd)
  have hcl : sumcheckClaims Verifier.plain (_root_.Flock.Setup.ofCircuit t) (honestProof s t w ρ ω r) red ++
      honestExtras s t ω = claimsOf s t w ρ ω r := by
    unfold claimsOf
    rw [show zcOutOf s t w ρ ω r = (red.plain (honestProof s t w ρ ω r)).1 from (congrArg Prod.fst hred).symm,
      show lcOutOf s t w ρ ω r = (red.plain (honestProof s t w ρ ω r)).2 from (congrArg Prod.snd hred).symm]
    rfl
  have hs := sw_run B w ρ ω r hw hω hr hR
  rw [With.ringSwitchWith_std] at hs
  change _root_.Flock.ringSwitch _ (sumcheckClaims Verifier.plain (_root_.Flock.Setup.ofCircuit t)
    (honestProof s t w ρ ω r) red ++ honestExtras s t ω) (honestProof s t w ρ ω r).ringSwitches _ = _ at h₂
  have hs' : _root_.Flock.ringSwitch (_root_.Flock.Setup.ofCircuit t).m (claimsOf s t w ρ ω r)
      (honestProof s t w ρ ω r).ringSwitches ⟨t'.rounds, (lcEnd s t w ρ ω r).k, (lcEnd s t w ρ ω r).pending⟩ = _ := hs
  rw [hcl, hs'] at h₂
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h₂.symm)
  obtain ⟨pend, hg⟩ := lg_run B w ρ ω r hw hω hr hR
  rw [With.ligeritoWith_std _ B.stated.named, Verifier.plain_opening, map_eq_pure_bind] at hg
  obtain ⟨a, u', hop, -⟩ := run_bind_ok hg
  exact settle_of_opening h₃ hop

/-- **The honest reduce phase over the direct proof's channel, in closed form** at the replies' coins, where the circuit
fold returned `full`. -/
theorem plain_reduce_closed (resp : ℕ → Hash.Msg) (st : Setup) (hm : 14 ≤ st.m) (cap : ByteArray) (tr : Trace)
    (s₀ : Transcript) (l : Array Hash.Msg) {full : Array F128}
    (hfold : st.fold.fold (coinOf (resp (l.size + 3 + (st.m - 6))) 0)
      (skipWeights (Zc.out st.m (Zc.coinsAt resp l.size) tr).z)
      ((Zc.out st.m (Zc.coinsAt resp l.size) tr).rho.extract 0 (st.fold.kLog - 6)) = .ok full)
    {red : Prover.Reduced} {u : Transcript} {c : Array Hash.Msg}
    (hrun : Verity.Local.go (Prover.reduce (asksT resp) Prover.clear (Verifier.maskedReducing st) none cap tr) (s₀, l) =
      .ok ((red, u), c)) :
    red.zc = Zc.out st.m (Zc.coinsAt resp l.size) tr ∧
      red.lc = Lc.out st.fold st.m tr (Zc.out st.m (Zc.coinsAt resp l.size) tr)
        (Lc.coinsAt resp (l.size + 3 + (st.m - 6)) (st.fold.kLog - 6)) := by
  rw [← FlockArgument.Prover.plainPhase_eq] at hrun
  unfold FlockArgument.Prover.plainPhase at hrun
  obtain ⟨l₁, hl₁, hz⟩ := Replay.zerocheckP_go resp hm st.digest cap tr s₀ l
  obtain ⟨z, e₁, hrun⟩ := go_bind_ok hrun
  obtain rfl := Except.ok.inj (e₁.symm.trans (zerocheckP_state resp st.m st.digest cap tr s₀ l _ _ hz))
  obtain ⟨z, e₂, hrun⟩ := go_bind_ok hrun
  rw [← hl₁] at hfold
  obtain ⟨l₂, -, hlc⟩ := Replay.lincheckP_go resp st.fold st.m tr (Zc.out st.m (Zc.coinsAt resp l.size) tr) full _ l₁
    hfold
  obtain rfl := Except.ok.inj (e₂.symm.trans (lincheckP_state resp st.fold st.m tr _ _ _ _ _ hlc))
  obtain ⟨rfl, -, -⟩ := go_pure_ok hrun
  rw [← hl₁]
  exact ⟨rfl, rfl⟩

set_option maxHeartbeats 1000000 in
/-- **The verifier's repetition accepts what the honest repetition recorded**, for Flock: `plain_repetition_accepts` at
the honest session's repetition over the direct proof's channel (`repP_state`), its every premise from a built setting,
a satisfying witness and good coins. -/
theorem plain_rep_mirrors (B : Built s t) {w : Claims.Flock.Wit} (hw : Traced t w) (ρ : ByteArray × Tape) {ω : Live s}
    (hω : ¬ outerOne s t ω) {r : ℕ} (hr : r < 2) :
    ∃ t', t'.rounds = honestRounds s t w ρ ω r ∧
      Mirrors (repRun Verifier.plain (_root_.Flock.Setup.ofCircuit t) (levelsOf t, 0) r (honestExtras s t ω)
        (honestProof s t w ρ ω r)) (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) () t' := by
  obtain ⟨t', hrep, hrr⟩ := honestRep_ok B w ρ ω r
  refine ⟨t', hrr, ?_⟩
  have hms : (_root_.Flock.Setup.ofCircuit t).merkle = MerkleScheme.hm96Sha512 := B.stated.leaves
  have hm14 := m14 B
  obtain ⟨hn, hL, hsd, hq, hext⟩ := fast100_ligerito B.levels
  have hseam := fast100_level _ _ B.levels
  have hcp := Lg.fast100_cap B.levels
  have hrem : ∀ i < (levelsOf t).levels.size - 1, remaining (levelsOf t) i =
      (levelsOf t).n - (levelsOf t).k0 - 3 * i + 1 := by
    intro i hi
    induction i with
    | zero => rfl
    | succ i ih => rw [remaining, ih (by omega)]; omega
  have hinside : ∀ b < (levelsOf t).levels.size, ∀ coins, ∀ q ∈ positions (lvl (levelsOf t) b) coins,
      q < 2 ^ (lvl (levelsOf t) b).d := fun b hb coins => Lg.positions_lt_d (hseam _ (Lg.getD_mem _ hb)) coins
  have hfits : ∀ b < (levelsOf t).levels.size, (lvl (levelsOf t) b).cap ≤ (lvl (levelsOf t) b).d :=
    fun b hb => hcp _ (Lg.getD_mem _ hb)
  obtain ⟨wf, hsat⟩ := hw
  obtain ⟨hzb, hab, hbb⟩ := FlockComplete.ZkTables.trace_bits t wf (matrices B) w
  rw [← honestTrace_eq] at hzb hab hbb
  have hcm : honestCommit t w ρ = Prover.committed MerkleScheme.hm96Sha512 (lvl (levelsOf t) 0).cap
      (lvl (levelsOf t) 0).d (encodeRows (lvl (levelsOf t) 0) (packed (honestTrace t w) t.m))
      ((Array.range (2 ^ (lvl (levelsOf t) 0).d)).map fun q => fitBytes MerkleScheme.hm96Sha512.saltBytes (ρ.2.salt 0 0 0 q)) := by
    have h := honestCommit_ok (t := t) w ρ
    rw [hms, Verity.Flock.Argument.Prover.commitP_eq _ _ _ _ _ (fun _ _ => rfl) fun _ _ => rfl] at h
    exact (Except.ok.inj h).symm
  have hsz := FlockSoundness.Discharge.DecodeZL.decodeProof_sizes _ _ _ (rep_decodes B w ⟨wf, hsat⟩ ρ ω r hr)
  set resp := liveAnswers s ω with hresp
  have hrun := repP_state resp _root_.Flock.Sha512.hash (_root_.Flock.Setup.ofCircuit t) (levelsOf t) (honestTrace t w)
    (packed (honestTrace t w) t.m) (honestCommit t w ρ) (honestExtras s t ω) (ρ.2.salt 0 r) (ρ.2.nonce 0 r)
    (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) (sendsBefore s t w ρ ω r) _ _ hrep
  refine plain_repetition_accepts (asksT resp) (s := (_root_.Flock.Transcript.init #[]
      (s.spec.domain s.spec.tables[0]! r).toUTF8, sendsBefore s t w ρ ω r)) (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
    (FlockArgument.Prover.hashed_named _ B.stated.named) (honestTrace t w) (packed (honestTrace t w) t.m)
    (honestCommit t w ρ) (honestExtras s t ω) (ρ.2.salt 0 r) (ρ.2.nonce 0 r) 0 r hm14 rfl (traced_r1cs B ⟨wf, hsat⟩)
    (stmtOf t wf (regionsOf t)) (stmtOf_fold t wf _) (fun α β lw ρ ts v h => ⟨_, FlockLevel3.folded_ok t α β lw ρ ts v h⟩)
    rfl (Readable.zOf 1 w 0 t.m) hsat.2.1 hzb hab hbb hL (fun i hi => by rw [hrem i hi]; omega)
    (fun i hi => by rw [hrem i (by omega)]; omega)
    (opens_fitted _ _ (by rw [hms]; exact Prover.sized_hm96) hfits hinside _) (fun coins => ?_) rfl hrun
    (fun red u c₀ hred => ?_) ?_ (plain_settles B ⟨wf, hsat⟩ ρ hω hr hrr)
  · rw [hcm, hms]
    refine Prover.check_accepts Prover.sized_hm96 (hfits 0 (by omega)) _ _ _ (Verifier.positions_size _ coins)
      (fun j hj => ?_) (fun q hq => Prover.codeword_wide _ _ q hq) fun q hq => ?_
    · have hj' : j < (positions (lvl (levelsOf t) 0) coins).size := by rw [Verifier.positions_size]; exact hj
      rw [getElem!_pos _ j hj']
      exact hinside 0 (by omega) coins _ (Array.getElem_mem hj')
    · rw [getElem!_pos _ q (by rw [Array.size_map, Array.size_range]; exact hq)]
      simp only [Array.getElem_map, Array.getElem_range]
      exact Replay.Lg.fitBytes_size' _ _
  · obtain ⟨hzc, hlc⟩ := plain_reduce_closed resp (_root_.Flock.Setup.ofCircuit t) hm14 _ (honestTrace t w) _ _
      (fold_eq B w ρ ω r) hred
    constructor
    · intro k _
      rw [hzc]
      refine FlockSoundness.Discharge.Composed.Zerocheck.pinned_append_ne_one _ (fun k hk => ?_) k
      rw [Array.size_map, Array.size_range] at hk
      rw [FlockSoundness.Discharge.Composed.Zerocheck.get_map_range _ hk]
      exact outer_ne_one B w ρ ω r hω hr k hk
    · have hpts : ∀ p ∈ (linkPoints s ω).toList, p.size = t.mPts := by
        intro p hp
        obtain ⟨i, -, rfl⟩ := Array.mem_map.1 (Array.mem_toList_iff.1 hp)
        simp [B.stated.spec_eq, _root_.Flock.Stmt.spec]
      have key := claims_switch t wf B.wf.2 B.size.1 _ hsat (honestTrace t w) hzb (zcCoins s t w ρ ω r)
        (lcCoins s t w ρ ω r) (linkPoints s ω) hpts
      unfold Prover.claimsOf
      rw [hzc, hlc]
      exact key
  · rw [hsz.yr]
    show 2 ^ ((levelsOf t).ext + 1) = _
    rw [hrem _ (by omega), hext]
    congr 1
    omega

end Session

end FlockArgument.Direct
