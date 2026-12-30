import Proofs.Constructions.FlockTyped.DeployedRepetition
import Proofs.Flock.VBridge.Family.Structure
import Proofs.Flock.Soundness.Discharge.DecodeZL.Sizes

/-! **The typed checks of the three phases make the deployed phases accept**, on a record that answers the proof's
messages (`phases_accept`; at a statement's own constraints `statement_phases_accept`, and both directions
`statement_phases_iff`). One refusal of the deployed phases is no typed equation: the deployed proof carries the
zerocheck's c a second time, as `finalC`, and the deployed zerocheck refuses a copy that differs from the c both
verifiers compute from the row. No byte the verifier frames holds it, so the typed equations accept the proof with c
written in its place (`statement_phases_filled`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup ZcOut LcOut CircuitFold Switched Transcript bindAndZerocheck abcClaims)
open _root_.Flock.RecAlgebra (zcFold)

/-- The replay after the zerocheck: past its rounds, its last two numbers framed and not yet answered. -/
def afterZerocheck (m : ℕ) (p : _root_.Flock.ZerocheckProof) (t : Transcript) : Transcript :=
  ⟨t.rounds, t.k + 3 + (m - 6), ⟨(encs [.one p.finalA, .one p.finalB]).toArray⟩⟩

/-- The replay after the lincheck. -/
def afterLincheck (m kLog : ℕ) (t : Transcript) : Transcript :=
  ⟨t.rounds, t.k + 3 + (m - 6) + 3 + (kLog - 6), ByteArray.empty⟩

/-- **The record answers the three phases' messages**: each round issued the coins asked for, after the bytes the
    verifier frames from the statement and the proof. -/
structure PhasesAnswered (m kLog claims : ℕ) (digest cap : ByteArray) (p : _root_.Flock.Proof) (t : Transcript) :
    Prop where
  zerocheck : ZerocheckAnswered m digest cap p.zerocheck t
  lincheck : LcAnswered (afterZerocheck m p.zerocheck t) kLog p.lincheck
  ringSwitch : RsRounds (afterLincheck m kLog t) p.ringSwitches claims
    (fun k => (t.rounds[(afterLincheck m kLog t).k + k]!).coins) (t.rounds[(afterLincheck m kLog t).k + claims]!).coins

/-- The deployed zerocheck's accepting run from the typed product, with the replay it leaves. -/
theorem zerocheck_accept (S : Constraints) (hm : 14 ≤ S.m) (digest cap : ByteArray) (p : _root_.Flock.ZerocheckProof)
    (t : Transcript) (answered : ZerocheckAnswered S.m digest cap p t)
    (sent : p.finalC = (checkZerocheck skip pinned S (zerocheckResponse S p) (zerocheckCoins S t.rounds t.k)).1.c)
    (product : (checkZerocheck skip pinned S (zerocheckResponse S p) (zerocheckCoins S t.rounds t.k)).2.Holds) :
    ∃ out, bindAndZerocheck S.m digest cap p t = .ok (out, afterZerocheck S.m p t) := by
  obtain ⟨t', h, rounds, k, pending⟩ := _root_.Flock.RecAlgebra.bindAndZerocheck_of_checks S.m hm digest cap p t
    answered.first answered.outer answered.z answered.rounds answered.first_bytes answered.outer_bytes answered.z_bytes
    answered.rounds_bytes rfl rfl (C := fun i => (t.rounds[t.k + 3 + i]!).coins) (fun _ _ => rfl)
    ((zerocheck_c_eq S p t.rounds t.k).trans sent.symm)
    (Prod.ext ((zerocheck_claim_eq S p t.rounds t.k).trans product) rfl)
  have e : t' = afterZerocheck S.m p t := by
    obtain ⟨R, K, ⟨d⟩⟩ := t'
    dsimp only at rounds k pending
    subst rounds k
    rw [afterZerocheck, ← pending]
  exact ⟨_, e ▸ h⟩

/-- The deployed lincheck's accepting run from the typed equation, with the replay it leaves. -/
theorem lincheck_accept (S : Constraints) (c : CircuitFold) (realizes : FoldRealizes c S.model) (zc : ZcOut)
    (ev : Evaluations F128 F128 S) (p : _root_.Flock.LincheckProof) (t : Transcript) (same : Outputs S zc ev)
    (answered : LcAnswered t S.kLog p)
    (returns : ∃ w, c.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights zc.z) (zc.rho.extract 0 (S.kLog - 6)) (lincheckEnd S zc p t).2 = .ok w)
    (holds : Hold (checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)).2) :
    ∃ out, _root_.Flock.lincheck c zc p t = .ok (out, ⟨t.rounds, t.k + 2 + (S.kLog - 6) + 1, ByteArray.empty⟩) := by
  obtain ⟨w, hw⟩ := returns
  have kLog : c.kLog = S.kLog := realizes.kLog
  rw [← kLog] at answered
  have run := lincheck_of_checks c zc p t answered (ts := (lincheckEnd S zc p t).2) (comb := w)
    (by
      rw [kLog]
      exact Prod.ext ((lincheck_equation_iff S c zc ev p t realizes same hw).mpr holds).symm rfl)
    (by rw [kLog]; exact hw) (folded_size S c realizes (lincheckEnd_coins S zc p t).1 hw)
  rw [kLog] at run
  exact ⟨_, run⟩

/-- **The typed checks make the deployed phases accept**, from the same proof and record, one after the other. Taken:
    the circuit fold realizes the constraints and returns, the link claims are the typed ones, the record answers, the
    proof has one slice of 128 numbers a claim, and it repeats the computed c. -/
theorem phases_accept (S : Constraints) (hm : 14 ≤ S.m) (c : CircuitFold) (realizes : FoldRealizes c S.model)
    (returns : ∀ (α β : F128) (lw ρ ts : Array F128), lw.size = 64 → ρ.size = S.kLog - 6 →
      ∃ w, c.folded α β lw ρ ts = .ok w)
    (digest cap : ByteArray) (p : _root_.Flock.Proof) (t : Transcript) (wf : RoundsWF t.rounds)
    (answered : PhasesAnswered S.m S.kLog S.claims digest cap p t) (count : p.ringSwitches.size = S.claims)
    (slices : ∀ k < S.claims, (p.ringSwitches[k]!).size = 128)
    (extras : Array _root_.Flock.Claim) (links : Fin (2 * S.regions.length) → Claim F128 F128 S)
    (hx : extras.size = 2 * S.regions.length) (hl : ∀ i, IsClaim S extras[i.val]! (links i)) :
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let k₀ := t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)
    let b := checkRingSwitch packing S (gather q.1 (r.1.cClaim lagrange) links)
      (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds k₀)
    p.zerocheck.finalC = r.1.c → r.2.Holds → Hold q.2 → Hold b.2 →
      ∃ (zc : ZcOut) (lc : LcOut) (T : F128) (sws : Array Switched),
        bindAndZerocheck S.m digest cap p.zerocheck t = .ok (zc, afterZerocheck S.m p.zerocheck t) ∧
        _root_.Flock.lincheck c zc p.lincheck (afterZerocheck S.m p.zerocheck t) =
          .ok (lc, afterLincheck S.m S.kLog t) ∧
        _root_.Flock.ringSwitch S.m (abcClaims S.m S.kLog zc lc ++ extras) p.ringSwitches (afterLincheck S.m S.kLog t) =
          .ok ((T, sws), ⟨t.rounds, k₀ + S.claims + 1, ByteArray.empty⟩) := by
  intro r q k₀ b sent product hq hb
  obtain ⟨zc, first⟩ := zerocheck_accept S hm digest cap p.zerocheck t answered.zerocheck sent product
  obtain ⟨-, -, same, -⟩ := zerocheck_run S hm digest cap p.zerocheck t _ zc wf first
  have six := S.six
  obtain ⟨lc, second⟩ := lincheck_accept S c realizes zc r.1 p.lincheck _ same answered.lincheck
    (returns _ _ _ _ _ (skipWeights_size _) (by
      rw [Array.size_extract, same.ρ_size]; unfold Constraints.m; omega)) hq
  have e : (⟨(afterZerocheck S.m p.zerocheck t).rounds, (afterZerocheck S.m p.zerocheck t).k + 2 + (S.kLog - 6) + 1,
      ByteArray.empty⟩ : Transcript) = afterLincheck S.m S.kLog t := by
    simp only [afterZerocheck, afterLincheck, Transcript.mk.injEq, true_and, and_true]
    omega
  rw [e] at second
  obtain ⟨-, -, h₀, h₁, -⟩ := phases_run S hm c realizes digest cap p t _ _ zc lc wf first second
  obtain ⟨size, claims⟩ := gather_isClaim S (abcClaims S.m S.kLog zc lc) extras q.1 (r.1.cClaim lagrange) links rfl
    h₀ h₁ hx hl
  have third := ringSwitch_run S.m (abcClaims S.m S.kLog zc lc ++ extras) p.ringSwitches (afterLincheck S.m S.kLog t)
    _ _ (by rw [size]; unfold Constraints.claims; omega) (by rw [size]; exact count)
    (fun k hk => by
      have h := claims ⟨k, by omega⟩
      exact ⟨slices k (by omega), h.skip_size, h.size⟩)
    (fun k hk => by
      refine (equation_iff S (by omega) (claims ⟨k, by omega⟩) p.ringSwitches[k]!).mp (hb _ ?_)
      simp only [b, checkRingSwitch_eq, List.mem_map, List.mem_finRange, true_and]
      exact ⟨⟨k, by omega⟩, rfl⟩)
    (by rw [size]; exact answered.ringSwitch)
  rw [size] at third
  exact ⟨zc, lc, _, _, first, second, third⟩

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- What a decoded proof gives the ring switch: one slice a claim, 128 numbers each. -/
theorem decoded_slices (sch : _root_.Flock.Schedule) (bytes : ByteArray) (p : _root_.Flock.Proof)
    (decoded : _root_.Flock.decodeProof
      (shapeOf (Setup.ofCircuit st) sch (2 * (constraintsOf st h wf).regions.length)) bytes = .ok p) :
    p.ringSwitches.size = (constraintsOf st h wf).claims ∧
      ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128 := by
  have sizes := Discharge.DecodeZL.decodeProof_sizes _ _ _ decoded
  have count : p.ringSwitches.size = (constraintsOf st h wf).claims := sizes.rs
  refine ⟨count, fun k hk => ?_⟩
  rw [getElem!_pos _ k (by omega)]
  exact sizes.rsEach _ (Array.getElem_mem _)

/-- **At a statement's own constraints, the typed checks make the deployed phases accept**, the link claims included:
    the converse of `statement_phases`, which gives what the ring switch hands on. -/
theorem statement_phases_accept (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hm : 14 ≤ st.m) (digest cap : ByteArray)
    (p : _root_.Flock.Proof) (t : Transcript) (record : RoundsWF t.rounds) (points : Array (Array F128))
    (two : points.size = 2) (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (answered : PhasesAnswered st.m st.c.kLog (constraintsOf st h wf).claims digest cap p t)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128) :
    let S := constraintsOf st h wf
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let k₀ := t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)
    let b := checkRingSwitch packing S (gather q.1 (r.1.cClaim lagrange) (link S (linkPoints S points)))
      (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds k₀)
    p.zerocheck.finalC = r.1.c → r.2.Holds → Hold q.2 → Hold b.2 →
      ∃ (extras : Array _root_.Flock.Claim) (zc : ZcOut) (lc : LcOut) (T : F128) (sws : Array Switched),
        st.extraClaims points = .ok extras ∧
        bindAndZerocheck st.m digest cap p.zerocheck t = .ok (zc, afterZerocheck st.m p.zerocheck t) ∧
        _root_.Flock.lincheck st.circuitFold zc p.lincheck (afterZerocheck st.m p.zerocheck t) =
          .ok (lc, afterLincheck st.m st.c.kLog t) ∧
        _root_.Flock.ringSwitch st.m (abcClaims st.m st.c.kLog zc lc ++ extras) p.ringSwitches
          (afterLincheck st.m st.c.kLog t) = .ok ((T, sws), ⟨t.rounds, k₀ + S.claims + 1, ByteArray.empty⟩) := by
  intro S r q k₀ b sent product hq hb
  obtain ⟨extras, links⟩ := FlockVBridge.Family.extraClaims_exists st points region_bytes
  obtain ⟨hx, hl⟩ := statement_link st h wf points two size extras links
  have m : S.m = st.m := constraintsOf_m st h wf
  rw [← m] at answered hm
  obtain ⟨zc, lc, T, sws, run⟩ := phases_accept S hm st.circuitFold (constraints_fold st h _)
    (fun α β lw ρ ts hlw hρ => by
      obtain ⟨v, hv⟩ := FlockComplete.JsonRT.fold_ok st h.hk6 slots α hlw hρ
      exact ⟨_, FlockLevel3.folded_ok st α β lw ρ ts v hv⟩)
    digest cap p t record answered count slices extras _ hx hl sent product hq hb
  rw [m] at run
  refine ⟨extras, zc, lc, T, sws, links, ?_⟩
  simp only [k₀, m]
  exact run

/-- **The deployed phases and the typed checks accept the same proofs**, on a record that answers them: the deployed
    calls all return exactly when the typed product and equations hold and the proof repeats the computed c. -/
theorem statement_phases_iff (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hm : 14 ≤ st.m) (digest cap : ByteArray)
    (p : _root_.Flock.Proof) (t : Transcript) (record : RoundsWF t.rounds) (points : Array (Array F128))
    (two : points.size = 2) (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (answered : PhasesAnswered st.m st.c.kLog (constraintsOf st h wf).claims digest cap p t)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128) :
    let S := constraintsOf st h wf
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let b := checkRingSwitch packing S (gather q.1 (r.1.cClaim lagrange) (link S (linkPoints S points)))
      (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds (t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)))
    (∃ extras zc t₁ lc t₂ out t₃, st.extraClaims points = .ok extras ∧
        bindAndZerocheck st.m digest cap p.zerocheck t = .ok (zc, t₁) ∧
        _root_.Flock.lincheck st.circuitFold zc p.lincheck t₁ = .ok (lc, t₂) ∧
        _root_.Flock.ringSwitch st.m (abcClaims st.m st.c.kLog zc lc ++ extras) p.ringSwitches t₂ = .ok (out, t₃)) ↔
      p.zerocheck.finalC = r.1.c ∧ r.2.Holds ∧ Hold q.2 ∧ Hold b.2 := by
  intro S r q b
  constructor
  · rintro ⟨extras, zc, t₁, lc, t₂, ⟨T, sws⟩, t₃, links, first, second, third⟩
    obtain ⟨hz, hq, hb, -⟩ := statement_phases st h wf hm digest cap p t t₁ t₂ t₃ zc lc record points two size extras T
      sws links first second third
    refine ⟨?_, hz, hq, hb⟩
    have m : S.m = st.m := constraintsOf_m st h wf
    rw [← m] at first hm
    exact (zerocheck_run S hm digest cap p.zerocheck t t₁ zc record first).1
  · rintro ⟨sent, hz, hq, hb⟩
    obtain ⟨extras, zc, lc, T, sws, links, first, second, third⟩ := statement_phases_accept st h wf slots region_bytes
      hm digest cap p t record points two size answered count slices sent hz hq hb
    exact ⟨extras, zc, _, lc, _, _, _, links, first, second, third⟩

/-- **The typed checks alone**: where the product and the equations hold, the deployed phases accept the proof with the
    computed c written as its `finalC`, which neither the typed response nor any framed byte reads. -/
theorem statement_phases_filled (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hm : 14 ≤ st.m) (digest cap : ByteArray)
    (p : _root_.Flock.Proof) (t : Transcript) (record : RoundsWF t.rounds) (points : Array (Array F128))
    (two : points.size = 2) (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (answered : PhasesAnswered st.m st.c.kLog (constraintsOf st h wf).claims digest cap p t)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128) :
    let S := constraintsOf st h wf
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let b := checkRingSwitch packing S (gather q.1 (r.1.cClaim lagrange) (link S (linkPoints S points)))
      (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds (t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)))
    r.2.Holds → Hold q.2 → Hold b.2 →
      ∃ extras zc t₁ lc t₂ out t₃, st.extraClaims points = .ok extras ∧
        bindAndZerocheck st.m digest cap { p.zerocheck with finalC := r.1.c } t = .ok (zc, t₁) ∧
        _root_.Flock.lincheck st.circuitFold zc p.lincheck t₁ = .ok (lc, t₂) ∧
        _root_.Flock.ringSwitch st.m (abcClaims st.m st.c.kLog zc lc ++ extras) p.ringSwitches t₂ = .ok (out, t₃) := by
  intro S r q b hz hq hb
  have a := answered.zerocheck
  exact (statement_phases_iff st h wf slots region_bytes hm digest cap
    { p with zerocheck := { p.zerocheck with finalC := r.1.c } } t record points two size
    ⟨⟨a.first, a.outer, a.z, a.rounds, a.first_bytes, a.outer_bytes, a.z_bytes, a.rounds_bytes⟩, answered.lincheck,
      answered.ringSwitch⟩ count slices).mpr ⟨rfl, hz, hq, hb⟩

end statement

end Constructions.FlockTyped.Deployed
