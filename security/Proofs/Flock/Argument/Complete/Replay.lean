import Proofs.Flock.Argument.Complete.Checks
import Proofs.Flock.Argument.Complete.Rounds
import Proofs.Flock.Argument.Statement.Plain
import Proofs.Flock.Soundness.Discharge.HiddenExec.Accepts
import Proofs.Flock.Claims.Complete.ZkTables.RunsGo

/-!
# Each repetition's check replays on the prover's rounds

At a built setting, on a witness that satisfies the statement (`Traced`), where no zerocheck outer coin is one, each step
of the verifier's check of a repetition returns on the prover's rounds, from the transcript the step before it left, and
the last consumes every round (`rep_zerocheck`, `rep_lincheck`, `rep_ringSwitch`, `rep_ligerito`, `rep_consumed`).
Every step's own lemma is the deployed one at raw values (`Claims/Complete/Replay/`); what is read here is
that the setting's statement and the witness give their premises, and that the coins are the run's.

* `matrices`, `traced_r1cs`: the statement's matrices are the model's, so the honest trace satisfies the block R1CS.
* `outer_ne_one`: the zerocheck's outer coins are the coins after round 1 of the repetition.
* `parts`, `carried`: the repetition in closed form: its proof's parts, and the prover's rounds in the recorded ones
  through each step.
* `zc_run`, `lc_run`, `sw_run`, `lg_run`: each step returns, at the value the closed form gives.
-/

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockDeploy (sha512 out64_sha512 hOf_sha512)
open FlockComplete (Tape Trace val flat packed coinOf traceOf switchVec basisVals)
open FlockComplete.Replay
open _root_.Flock (F128 F256 Transcript Claim ZcOut LcOut Proof skipWeights)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The statement and the trace -/

/-- The statement's placed matrices are the model's, in either mode. -/
theorem matrices_of {tg : _root_.Flock.Tags} (B : Stated tg s t)
    (hpin : _root_.Flock.HmRow.pinnedCount t.c.metaJ = 0) :
    ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
      FlockLevel3.placedB t a b = matB t a.val b.val := by
  have S := FlockSoundness.Discharge.Hidden.setupHidden_spec' B.hidden
  have hC := FlockSoundness.Discharge.Hidden.committed_of_commit S.parse
  have hW := hC.netWidths B.tags.untyped
  have hK := hC.netKinds B.tags.untyped
  have L := FlockSoundness.Discharge.Hidden.hidden_layout' B.tags.untyped B.hidden hpin
  exact fun a b => ⟨FlockSoundness.Discharge.Integrate.placedA_eqW hW hK L S.leaf a b,
    FlockSoundness.Discharge.Integrate.placedB_eqW hW hK L S.leaf a b⟩

/-- The statement's placed matrices are the model's. -/
theorem matrices (B : Built s t) : ∀ a b : Fin (2 ^ t.c.kLog), FlockLevel3.placedA t a b = matA t a.val b.val ∧
    FlockLevel3.placedB t a b = matB t a.val b.val :=
  matrices_of B.stated (FlockSoundness.Discharge.HiddenExec.setupTables_pinnedH B.tags.hidden
    (setupWith_ok (zk := false) (tg := fun i => i.tags) B.tags.hidden B.tags.hm96 B.count B.setup).1 0 (by simp))

theorem honestTrace_eq (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : honestTrace t w = traceOf t w.hid.toArray 0 := by
  simp [honestTrace, FlockComplete.tracesOf]

/-- **The honest trace of a satisfying witness satisfies the block R1CS.** -/
theorem traced_r1cs (B : Built s t) {w : Claims.Flock.Wit} (hw : Traced t w) : ∀ x < 2 ^ t.m,
    ((honestTrace t w).az[x]! && (honestTrace t w).bz[x]!) = (honestTrace t w).z[x]! := by
  obtain ⟨wf, hsat⟩ := hw
  intro x hx
  obtain ⟨hz, ha, hb⟩ := FlockComplete.ZkTables.trace_bits t wf (matrices B) w
  rw [honestTrace_eq]
  have key : aVec (stmtOf t wf (regionsOf t)) (_root_.Flock.Readable.zOf 1 w 0 t.m) ⟨x, hx⟩ *
      bVec (stmtOf t wf (regionsOf t)) (_root_.Flock.Readable.zOf 1 w 0 t.m) ⟨x, hx⟩ =
        _root_.Flock.Readable.zOf 1 w 0 t.m ⟨x, hx⟩ := by
    have h := hsat.1 ⟨x / 2 ^ t.c.kLog, (stmtOf t wf (regionsOf t)).block_index_lt ⟨x, hx⟩⟩
      ⟨x % 2 ^ t.c.kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩
    refine h.trans ?_
    show _root_.Flock.Readable.zOf 1 w 0 t.m _ = _
    congr 1
    apply Fin.ext
    show x / 2 ^ t.c.kLog * 2 ^ t.c.kLog + x % 2 ^ t.c.kLog = x
    exact Nat.div_add_mod' x _
  have bit : ∀ (b : Bool) (v : ZMod 2), (if b then (1 : FlockLevel3.GF128) else 0) = ((v.val : ℕ) : FlockLevel3.GF128) →
      _root_.Flock.Readable.toZ b = v := by
    intro b v h
    rw [Lc.bitF_toZ] at h
    have h01 : ((0 : ZMod 2).val : FlockLevel3.GF128) ≠ ((1 : ZMod 2).val : FlockLevel3.GF128) := by
      rw [show (0 : ZMod 2).val = 0 from rfl, show (1 : ZMod 2).val = 1 from rfl, Nat.cast_zero, Nat.cast_one]
      exact zero_ne_one
    have c2 : ∀ u : ZMod 2, u = 0 ∨ u = 1 := by decide
    rcases c2 (_root_.Flock.Readable.toZ b) with e | e <;> rcases c2 v with e' | e' <;> rw [e, e'] at h ⊢
    · exact absurd h h01
    · exact absurd h.symm h01
  have ea := bit _ _ (ha ⟨x, hx⟩)
  have eb := bit _ _ (hb ⟨x, hx⟩)
  have ez := bit _ _ (hz ⟨x, hx⟩)
  rw [← ea, ← eb] at key
  have mul : ∀ a b c : Bool, _root_.Flock.Readable.toZ a * _root_.Flock.Readable.toZ b = _root_.Flock.Readable.toZ c →
      (a && b) = c := by decide
  exact mul _ _ _ (key.trans ez.symm)

/-! ## A repetition in closed form -/

section Closed

variable (s t) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s) (r : ℕ)

/-- How many bodies the session sent before repetition `r`. -/
def sentBefore : ℕ := (sendsBefore s t w ρ ω r).size

/-- The zerocheck's coins. -/
def zcCoins : Zc.Challenges := Zc.coinsAt (liveAnswers s ω) (sentBefore s t w ρ ω r)

def zcOutOf : ZcOut := Zc.out t.m (zcCoins s t w ρ ω r) (honestTrace t w)

/-- The lincheck's coins. -/
def lcCoins : Lc.Challenges :=
  Lc.coinsAt (liveAnswers s ω) (sentBefore s t w ρ ω r + 3 + (t.m - 6)) (t.c.kLog - 6)

/-- The circuit's fold at the lincheck's `α`. -/
def foldOf : Array F128 := val (t.circuitFold.fold ((lcCoins s t w ρ ω r).ca 0) (skipWeights (zcOutOf s t w ρ ω r).z)
  ((zcOutOf s t w ρ ω r).rho.extract 0 (t.c.kLog - 6)))

def lcOutOf : LcOut :=
  Lc.out t.circuitFold t.m (honestTrace t w) (zcOutOf s t w ρ ω r) (lcCoins s t w ρ ω r)

/-- The claims the repetition opens. -/
def claimsOf : Array Claim :=
  _root_.Flock.abcClaims t.m t.c.kLog (zcOutOf s t w ρ ω r) (lcOutOf s t w ρ ω r) ++ honestExtras s t ω

/-- The ring switch's coins. -/
def rsCoins : Rs.Challenges :=
  Rs.coinsAt (liveAnswers s ω) (sentBefore s t w ρ ω r + 3 + (t.m - 6) + 3 + (t.c.kLog - 6)) (claimsOf s t w ρ ω r).size

/-- The prover's transcript after the zerocheck, the lincheck and the ring switch. -/
def zcEnd : Transcript :=
  Zc.tEnd t.m (_root_.Flock.Setup.ofCircuit t).digest (flat (honestCommit t w ρ).cap) (zcCoins s t w ρ ω r)
    (honestTrace t w) (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8)

def lcEnd : Transcript := Lc.tEnd t.circuitFold t.m (honestTrace t w) (zcOutOf s t w ρ ω r) (foldOf s t w ρ ω r)
  (lcCoins s t w ρ ω r) (zcEnd s t w ρ ω r)

def rsEnd : Transcript :=
  Rs.tEnd (honestTrace t w) (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r) (lcEnd s t w ρ ω r)

/-- Ligerito's coins at the repetition's round `k`. -/
def lgCoin : ℕ → ℕ → F128 := Lg.cfOf (liveAnswers s ω) (sentBefore s t w ρ ω r)

/-- The batched claim. -/
def batched : F128 := Rs.T (honestTrace t w) (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r)

/-- The rounds a record's reader holds of the repetition. -/
def keptRounds : Array _root_.Flock.Round :=
  (honestRounds s t w ρ ω r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash)

end Closed

section Walk

variable (B : Built s t) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s) (r : ℕ)
include B

theorem m14 : 14 ≤ (_root_.Flock.Setup.ofCircuit t).m := by
  have := B.size.1
  show 14 ≤ t.m
  omega

theorem fold_eq : t.circuitFold.fold ((lcCoins s t w ρ ω r).ca 0) (skipWeights (zcOutOf s t w ρ ω r).z)
    ((zcOutOf s t w ρ ω r).rho.extract 0 (t.c.kLog - 6)) = .ok (foldOf s t w ρ ω r) := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  obtain ⟨full, hfold⟩ := repP_fold (liveAnswers s ω) _ _ _ _ _ _ _ _ _ (m14 B) _ _ h
  have e : t.circuitFold.fold ((lcCoins s t w ρ ω r).ca 0) (skipWeights (zcOutOf s t w ρ ω r).z)
    ((zcOutOf s t w ρ ω r).rho.extract 0 (t.c.kLog - 6)) = .ok full := hfold
  unfold foldOf
  rw [e]
  rfl

/-- **The proof's parts are the prover's closed forms.** -/
theorem parts : (honestProof s t w ρ ω r).cap = (honestCommit t w ρ).cap ∧
    (honestProof s t w ρ ω r).zerocheck = Zc.proof t.m (zcCoins s t w ρ ω r) (honestTrace t w) ∧
    (honestProof s t w ρ ω r).lincheck = Lc.proof t.circuitFold t.m (honestTrace t w) (zcOutOf s t w ρ ω r)
      (foldOf s t w ρ ω r) (lcCoins s t w ρ ω r) ∧
    (honestProof s t w ρ ω r).ringSwitches = Rs.proof (honestTrace t w) (claimsOf s t w ρ ω r) := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  obtain ⟨hz, hc⟩ := repP_zerocheck (liveAnswers s ω) _ _ _ _ _ _ _ _ _ (m14 B) _ _ h
  exact ⟨hc, hz, repP_lincheck (liveAnswers s ω) _ _ _ _ _ _ _ _ _ (m14 B) _ _ (fold_eq B w ρ ω r) h,
    repP_ringSwitch (liveAnswers s ω) _ _ _ _ _ _ _ _ _ (m14 B) _ _ (fold_eq B w ρ ω r) h⟩

/-- **The rounds a reader holds carry the prover's**, through each step, and end with Ligerito's. -/
theorem carried : Agrees (keptRounds s t w ρ ω r) (rsEnd s t w ρ ω r).rounds 0 ∧
    Agrees (keptRounds s t w ρ ω r) (lcEnd s t w ρ ω r).rounds 0 ∧
    Agrees (keptRounds s t w ρ ω r) (zcEnd s t w ρ ω r).rounds 0 ∧
    (honestProof s t w ρ ω r).ligerito.initialCap = (honestCommit t w ρ).cap ∧
    Agrees (keptRounds s t w ρ ω r) (Lg.out (honestProof s t w ρ ω r).ligerito (lgCoin s t w ρ ω r) (levelsOf t)
      (batched s t w ρ ω r) (honestCommit t w ρ).cap (rsEnd s t w ρ ω r)).2.2.rounds 0 ∧
    (keptRounds s t w ρ ω r).size = (Lg.out (honestProof s t w ρ ω r).ligerito (lgCoin s t w ρ ω r) (levelsOf t)
      (batched s t w ρ ω r) (honestCommit t w ρ).cap (rsEnd s t w ρ ω r)).2.2.rounds.size := by
  obtain ⟨t', h, hrr⟩ := honestRep_ok B w ρ ω r
  have hf := fold_eq B w ρ ω r
  obtain ⟨hn, hL, hsd, hq, -⟩ := fast100_ligerito B.levels
  have hbytes : ∀ x ∈ t'.rounds, ∃ c, x.bytes = some c := by
    obtain ⟨rs, bs, hrs, -, hrec⟩ := FlockComplete.JsonRT.Rec.go (FlockComplete.JsonRT.repP_rec (liveAnswers s ω)
      _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _) h
    intro x hx
    exact FlockComplete.JsonRT.Recs.bytes hrec x
      (by rw [← show t'.rounds.toList = rs by simpa [_root_.Flock.Transcript.init] using hrs]; exact Array.mem_toList_iff.2 hx)
  have hag : Agrees (keptRounds s t w ρ ω r) t'.rounds 0 := by
    intro j hj _
    obtain ⟨c, hc⟩ := hbytes _ (Array.getElem_mem hj)
    refine ⟨FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash t'.rounds[j], ?_, rfl, rfl,
      by simp [FlockComplete.JsonRT.roundRec, hc]⟩
    unfold keptRounds
    rw [← hrr, Array.getElem?_map, Array.getElem?_eq_getElem hj]
    rfl
  have hpre : Prefix (rsEnd s t w ρ ω r).rounds t'.rounds :=
    repP_prefix (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ (m14 B) _ _ hf h
  have hlc : Prefix (lcEnd s t w ρ ω r).rounds t'.rounds := (Rs.prefix_tEnd _).trans hpre
  have hzc : Prefix (zcEnd s t w ρ ω r).rounds t'.rounds := (Lc.prefix_tEnd _).trans hlc
  obtain ⟨-, hcap, ht', -⟩ := repP_ligerito (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ (m14 B) hn hL hq
    _ rfl _ hf h
  have ht'' : t' = (Lg.out (honestProof s t w ρ ω r).ligerito (lgCoin s t w ρ ω r) (levelsOf t)
      (batched s t w ρ ω r) (honestCommit t w ρ).cap (rsEnd s t w ρ ω r)).2.2 := ht'
  refine ⟨hag.of_prefix hpre, hag.of_prefix hlc, hag.of_prefix hzc, hcap, by rw [← ht'']; exact hag, ?_⟩
  rw [← ht'']
  unfold keptRounds
  rw [Array.size_map, hrr]

omit B in
theorem zcEnd_k : (zcEnd s t w ρ ω r).k = (zcEnd s t w ρ ω r).rounds.size := by
  simp only [zcEnd, Zc.tEnd_k, Zc.tEnd_size]
  rfl

omit B in
theorem lcEnd_k : (lcEnd s t w ρ ω r).k = (lcEnd s t w ρ ω r).rounds.size := by
  simp only [lcEnd, Lc.tEnd_k, Lc.tEnd_size, zcEnd_k]

omit B in
theorem rsEnd_k : (rsEnd s t w ρ ω r).k = (rsEnd s t w ρ ω r).rounds.size := by
  simp only [rsEnd, Rs.tEnd_k, Rs.tEnd_size, lcEnd_k]

/-- **The zerocheck's outer coins are not one**, where `outerOne` does not hold. -/
theorem outer_ne_one (hω : ¬ outerOne s t ω) (hr : r < 2) : ∀ k < t.m - 13, (zcCoins s t w ρ ω r).c1 k ≠ 1 := by
  intro k hk h1
  apply hω
  refine ⟨(r, k), List.mem_flatMap.2 ⟨r, List.mem_range.2 hr, List.mem_map.2 ⟨k, List.mem_range.2 hk, rfl⟩⟩, ?_⟩
  have e : (zcCoins s t w ρ ω r).c1 k = coinOf (liveAnswers s ω (r * s.schedule.plan.length + 1 + 1)) k := by
    unfold zcCoins sentBefore
    rw [sendsBefore_size B]
    show coinOf (liveAnswers s ω _) k = _
    rw [show 1 + r * s.schedule.plan.length + 1 = r * s.schedule.plan.length + 1 + 1 by omega]
  rw [e] at h1
  exact h1

theorem claims_sizes : ∀ c ∈ claimsOf s t w ρ ω r, c.x.size = t.m - 6 := by
  have hpts : ∀ p ∈ (linkPoints s ω).toList, p.size = t.mPts := by
    intro p hp
    obtain ⟨i, -, rfl⟩ := Array.mem_map.1 (Array.mem_toList_iff.1 hp)
    simp [B.stated.spec_eq, _root_.Flock.Stmt.spec]
  exact claims_xsize t B.wf.1 B.wf.2 B.size.1 (honestTrace t w) (zcCoins s t w ρ ω r) (lcCoins s t w ρ ω r) (linkPoints s ω)
    hpts

section Traced

variable (hw : Traced t w) (hω : ¬ outerOne s t ω) (hr : r < 2)
include hw hω hr

/-- **The zerocheck replays** to the prover's output, where the prover's zerocheck stopped. -/
theorem zc_run : (_root_.Flock.bindAndZerocheckWith _root_.Flock.With.std t.m (_root_.Flock.Setup.ofCircuit t).digest
      (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck).run (repStart s t w ρ ω r) =
        .ok (zcOutOf s t w ρ ω r, ⟨keptRounds s t w ρ ω r, (zcEnd s t w ρ ω r).k, (zcEnd s t w ρ ω r).pending⟩) := by
  obtain ⟨hc, hz, -⟩ := parts B w ρ ω r
  rw [hc, hz]
  exact zerocheckWith_of _ (m14 B) _ _ (zcCoins s t w ρ ω r) (honestTrace t w)
    (_root_.Flock.Transcript.init #[] (s.spec.domain s.spec.tables[0]! r).toUTF8) rfl (carried B w ρ ω r).2.2.1
    (Zc.fold_final (m14 B) _ _ (traced_r1cs B hw) (outer_ne_one B w ρ ω r hω hr))

theorem zc_val : repZc s t w ρ ω r =
    (zcOutOf s t w ρ ω r, ⟨keptRounds s t w ρ ω r, (zcEnd s t w ρ ω r).k, (zcEnd s t w ρ ω r).pending⟩) := by
  unfold repZc
  rw [zc_run B w ρ ω r hw hω hr]
  rfl

/-- **The lincheck replays** to the prover's output. -/
theorem lc_run : (_root_.Flock.lincheckWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).fold
      (repZc s t w ρ ω r).1 (honestProof s t w ρ ω r).lincheck).run (repZc s t w ρ ω r).2 =
        .ok (lcOutOf s t w ρ ω r, ⟨keptRounds s t w ρ ω r, (lcEnd s t w ρ ω r).k, (lcEnd s t w ρ ω r).pending⟩) := by
  obtain ⟨-, -, hl, -⟩ := parts B w ρ ω r
  obtain ⟨wf, hsat⟩ := hw
  obtain ⟨hz, ha, hb⟩ := FlockComplete.ZkTables.trace_bits t wf (matrices B) w
  rw [← honestTrace_eq] at hz ha hb
  obtain ⟨comb, hcomb, hsize, hcheck⟩ := Lc.lcAlgebra_of (stmtOf t wf (regionsOf t)) t.circuitFold
    (stmtOf_fold t wf _) (fun α β lw ρ ts v h => ⟨_, FlockLevel3.folded_ok t α β lw ρ ts v h⟩) t.m rfl _ hsat.2.1 _ hz ha hb
    (zcCoins s t w ρ ω r) (lcCoins s t w ρ ω r) _ (fold_eq B w ρ ω r)
  rw [zc_val B w ρ ω r ⟨wf, hsat⟩ hω hr, hl]
  exact lincheckWith_of _ t.circuitFold t.m (honestTrace t w) (zcOutOf s t w ρ ω r) (foldOf s t w ρ ω r)
    (lcCoins s t w ρ ω r) (zcEnd s t w ρ ω r) (zcEnd_k w ρ ω r) ((carried B w ρ ω r).2.1.mono (Nat.zero_le _)) hcomb hsize
    hcheck

theorem lc_val : repLc s t w ρ ω r =
    (lcOutOf s t w ρ ω r, ⟨keptRounds s t w ρ ω r, (lcEnd s t w ρ ω r).k, (lcEnd s t w ρ ω r).pending⟩) := by
  unfold repLc
  rw [lc_run B w ρ ω r hw hω hr]
  rfl

theorem claims_val : repClaims s t w ρ ω r = claimsOf s t w ρ ω r := by
  unfold repClaims
  rw [zc_val B w ρ ω r hw hω hr, lc_val B w ρ ω r hw hω hr]
  rfl

/-- **The ring switch replays** to the prover's batched claim. -/
theorem sw_run : (_root_.Flock.ringSwitchWith _root_.Flock.With.std t.m (repClaims s t w ρ ω r)
      (honestProof s t w ρ ω r).ringSwitches).run (repLc s t w ρ ω r).2 =
        .ok ((batched s t w ρ ω r, Rs.sws (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r)),
          ⟨keptRounds s t w ρ ω r, (rsEnd s t w ρ ω r).k, (rsEnd s t w ρ ω r).pending⟩) := by
  obtain ⟨-, -, -, hs⟩ := parts B w ρ ω r
  obtain ⟨wf, hsat⟩ := hw
  obtain ⟨hz, -, -⟩ := FlockComplete.ZkTables.trace_bits t wf (matrices B) w
  rw [← honestTrace_eq] at hz
  have hpts : ∀ p ∈ (linkPoints s ω).toList, p.size = t.mPts := by
    intro p hp
    obtain ⟨i, -, rfl⟩ := Array.mem_map.1 (Array.mem_toList_iff.1 hp)
    simp [B.stated.spec_eq, _root_.Flock.Stmt.spec]
  have hall := switch_all (claims_switch t wf B.wf.2 B.size.1 _ hsat (honestTrace t w) hz (zcCoins s t w ρ ω r)
    (lcCoins s t w ρ ω r) (linkPoints s ω) hpts)
  rw [claims_val B w ρ ω r ⟨wf, hsat⟩ hω hr, lc_val B w ρ ω r ⟨wf, hsat⟩ hω hr, hs]
  exact ringSwitchWith_of _ t.m (honestTrace t w) (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r) (lcEnd s t w ρ ω r)
    (lcEnd_k w ρ ω r) (by simp [claimsOf, _root_.Flock.abcClaims]) ((carried B w ρ ω r).1.mono (Nat.zero_le _)) hall

theorem sw_val : repSw s t w ρ ω r = ((batched s t w ρ ω r, Rs.sws (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r)),
    ⟨keptRounds s t w ρ ω r, (rsEnd s t w ρ ω r).k, (rsEnd s t w ρ ω r).pending⟩) := by
  unfold repSw
  rw [sw_run B w ρ ω r hw hω hr]
  rfl

local instance lawfulBEqByteArrayComplete : LawfulBEq ByteArray where
  eq_of_beq h := ByteArray.ext (beq_iff_eq.1 h)
  rfl {a} := by show (a.data == a.data) = true; exact beq_self_eq_true _

/-- **Ligerito replays**, and stops at the rounds' end. -/
theorem lg_run : ∃ pending, (_root_.Flock.ligeritoWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle
      (levelsOf t) (repSw s t w ρ ω r).1.1 (honestProof s t w ρ ω r).cap (honestProof s t w ρ ω r).ligerito
      (_root_.Flock.basis (repSw s t w ρ ω r).1.2)).run (repSw s t w ρ ω r).2 =
        .ok ((), ⟨keptRounds s t w ρ ω r, (honestRounds s t w ρ ω r).size, pending⟩) := by
  obtain ⟨t', h, -⟩ := honestRep_ok B w ρ ω r
  have hf := fold_eq B w ρ ω r
  obtain ⟨hc, -⟩ := parts B w ρ ω r
  obtain ⟨-, -, -, hinit, hag, hsize⟩ := carried B w ρ ω r
  obtain ⟨hn, hL, hsd, hq, hext⟩ := fast100_ligerito B.levels
  have hsz := FlockSoundness.Discharge.DecodeZL.decodeProof_sizes _ _ _ (rep_decodes B w hw ρ ω r hr)
  have hmsg : (honestProof s t w ρ ω r).ligerito.messages.size =
    (levelsOf t).k0 + 8 + 7 * ((levelsOf t).levels.size - 1 - 1) := hsz.messages
  have hood : (honestProof s t w ρ ω r).ligerito.oodValues.size = 1 + 2 * ((levelsOf t).levels.size - 1) := hsz.oodValues
  have hqn : (honestProof s t w ρ ω r).ligerito.queryNonces.size = (levelsOf t).levels.size - 1 + 1 := hsz.queryNonces
  have hcn : (honestProof s t w ρ ω r).ligerito.consistencyNonces.size = (levelsOf t).levels.size - 1 + 1 :=
    hsz.consistencyNonces
  have hcbn : (honestProof s t w ρ ω r).ligerito.claimNonces.size = 3 * ((levelsOf t).levels.size - 1) + 2 :=
    hsz.claimNonces
  have hyr : (honestProof s t w ρ ω r).ligerito.finalProof.yr.size = 2 ^ ((levelsOf t).ext + 1) := hsz.yr
  -- the Merkle openings
  obtain ⟨hnode, hleaf⟩ := opsWith_widths out64_sha512 B.stated.registered
  rw [hOf_sha512] at hnode hleaf
  have hseam := fast100_level _ _ B.levels
  have hcp := Lg.fast100_cap B.levels
  obtain ⟨-, hop⟩ := repP_opens (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ (m14 B) hn hL hq _ rfl _ hf h
  have hM := Lg.merkleOk_of_opens hnode hleaf (fun j hj => hcp _ (Lg.getD_mem _ hj))
    (fun j hj coins => Lg.positions_lt_d (hseam _ (Lg.getD_mem _ hj)) coins) (honestCommit_ok w ρ) hop
  -- the final identity
  obtain ⟨-, l₃, t₄, hl₃, h1⟩ := repP_lig (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ (m14 B) _ rfl _ hf h
  obtain ⟨⟨hn7, -⟩, hsm⟩ := fast100_dims _ _ B.levels
  have hn' : (levelsOf t).n = t.m - 7 := by rw [hn7, hsm]
  have hx := claims_sizes B w ρ ω r
  have hfin := Lg.honest (liveAnswers s ω) _root_.Flock.Sha512.hash (_root_.Flock.Setup.ofCircuit t).merkle t.m
    (levelsOf t) (batched s t w ρ ω r) (honestCommit t w ρ) (packed (honestTrace t w) t.m)
    (basisVals (Rs.sws (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r)) (t.m - 7)) (ρ.2.salt 0 r) (ρ.2.nonce 0 r)
    (sentBefore s t w ρ ω r) (_root_.Flock.basis (Rs.sws (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r)))
    (rsEnd s t w ρ ω r) l₃ _ t₄ _ B.levels (by simp [packed, hn']) (by simp [basisVals, hn'])
    (Lg.rsSum_eq (honestTrace t w) _ (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r) hx)
    (Lg.commitP_rows (honestCommit_ok w ρ))
    (fun q e y hqe hy => by
      rw [hn'] at hqe ⊢
      exact Lg.basis_sws (claimsOf s t w ρ ω r) (rsCoins s t w ρ ω r) _ hx q e y hqe hy) hl₃ h1
  rw [sw_val B w ρ ω r hw hω hr, hc]
  obtain ⟨hrun, hk⟩ := Lg.ligeritoWith_of _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)
    (batched s t w ρ ω r) (honestCommit t w ρ).cap (honestProof s t w ρ ω r).ligerito _ (lgCoin s t w ρ ω r)
    (rsEnd s t w ρ ω r) (rsEnd_k w ρ ω r) (hag.mono (Nat.zero_le _))
    (by rw [hinit]; exact beq_self_eq_true _) hn hL hsd hq (by omega) (by omega) (by omega) (by omega)
    hcbn (by rw [hyr, hext]) (fun q e => _root_.Flock.RecAlgebra.basis_size _ q e) hM hfin
  rw [hk, ← hsize, show (keptRounds s t w ρ ω r).size = (honestRounds s t w ρ ω r).size by simp [keptRounds]] at hrun
  exact ⟨_, hrun⟩

end Traced

end Walk

/-! ## The steps -/

variable (B : Built s t)
include B

/-- **The zerocheck replays** on a repetition's rounds. -/
theorem rep_zerocheck :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
      (_root_.Flock.bindAndZerocheckWith _root_.Flock.With.std t.m (_root_.Flock.Setup.ofCircuit t).digest
        (flat (honestProof s t w ρ ω r).cap) (honestProof s t w ρ ω r).zerocheck).run (repStart s t w ρ ω r) =
          .ok (repZc s t w ρ ω r) := fun w hw ρ ω hω r hr => by
  rw [zc_val B w ρ ω r hw hω hr]
  exact zc_run B w ρ ω r hw hω hr

/-- **The lincheck replays** from where the zerocheck stopped. -/
theorem rep_lincheck :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
      (_root_.Flock.lincheckWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).fold (repZc s t w ρ ω r).1
        (honestProof s t w ρ ω r).lincheck).run (repZc s t w ρ ω r).2 = .ok (repLc s t w ρ ω r) := fun w hw ρ ω hω r hr => by
  rw [lc_val B w ρ ω r hw hω hr]
  exact lc_run B w ρ ω r hw hω hr

/-- **The ring switch replays** on the zerocheck's, the lincheck's and the extra claims. -/
theorem rep_ringSwitch :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
      (_root_.Flock.ringSwitchWith _root_.Flock.With.std t.m (repClaims s t w ρ ω r)
        (honestProof s t w ρ ω r).ringSwitches).run (repLc s t w ρ ω r).2 = .ok (repSw s t w ρ ω r) := fun w hw ρ ω hω r hr => by
  rw [sw_val B w ρ ω r hw hω hr]
  exact sw_run B w ρ ω r hw hω hr

/-- **Ligerito replays** on the batched claim. -/
theorem rep_ligerito :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
      (_root_.Flock.ligeritoWith _root_.Flock.With.std (_root_.Flock.Setup.ofCircuit t).merkle (levelsOf t)
        (repSw s t w ρ ω r).1.1 (honestProof s t w ρ ω r).cap (honestProof s t w ρ ω r).ligerito
        (_root_.Flock.basis (repSw s t w ρ ω r).1.2)).run (repSw s t w ρ ω r).2 = .ok (repLg s t w ρ ω r) := fun w hw ρ ω hω r hr => by
  obtain ⟨P, h⟩ := lg_run B w ρ ω r hw hω hr
  unfold repLg
  rw [h]
  rfl

/-- **A repetition's check consumes every round**. -/
theorem rep_consumed :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (ω : Live s), ¬ outerOne s t ω → ∀ r < 2,
      ((repLg s t w ρ ω r).2.k != (honestRounds s t w ρ ω r).size) = false := fun w hw ρ ω hω r hr => by
  obtain ⟨P, h⟩ := lg_run B w ρ ω r hw hω hr
  unfold repLg
  rw [h]
  exact bne_self_eq_false _

end FlockArgument
