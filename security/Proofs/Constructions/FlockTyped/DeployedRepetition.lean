import Proofs.Constructions.FlockTyped.DeployedChain
import Proofs.Constructions.FlockTyped.DeployedConstraints
import Proofs.Constructions.FlockTyped.DeployedOpeningRounds
import Proofs.Flock.Claims.Complete.Reps
import Proofs.Flock.Claims.Complete.Replay.LincheckAlgebra
import Proofs.Flock.Soundness.Discharge.Hidden.Commit

/-! **One accepting repetition of the deployed verifier, read by the typed `checkRepetition`** at the constraints its
own statement stands for (`constraintsOf`): both equation lists and the product hold on the decoded proof's numbers and
the record's coins (`repetition_run`), for each repetition of an accepted session (`verify_run`), with nothing assumed
of a statement the deployed setup built (`setup_wf`). What these leave is the deployed opening's own run, on the typed
batched claim's total. The lincheck's two directions at a statement are `statement_lincheck_iff`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup ZcOut LcOut Switched Round RunRecord SessionSpec bindAndZerocheck abcClaims PT_LOCAL)

/-- The record's link points, as the typed ones. -/
def linkPoints (S : Constraints) (points : Array (Array F128)) : LinkPoints F128 S := fun k t => (points[k.val]!)[t.val]!

/-- A decoded proof, as the typed response; its opening is given. -/
def repetitionResponse {Digest : Type} (S : Constraints) (p : _root_.Flock.Proof) (opening : OpeningResponse Digest F128) :
    RepetitionResponse Digest F128 F128 S :=
  ⟨zerocheckResponse S p.zerocheck, lincheckResponse S p.lincheck, ringSwitchResponse S p.ringSwitches, opening⟩

/-- The coins a repetition reads from its stream's rounds, from the first; the opening's are given. -/
def repetitionCoins (S : Constraints) (rounds : Array Round) (opening : OpeningCoins F128) : RepetitionCoins F128 S :=
  ⟨zerocheckCoins S rounds 0, lincheckCoins S rounds (0 + 3 + (S.m - 6)),
    ringSwitchCoins S rounds (0 + 3 + (S.m - 6) + 3 + (S.kLog - 6)), opening⟩

theorem lift_self {S : Constraints} (c : Claim F128 F128 S) : c.lift = c := by
  cases c
  simp only [Claim.lift, sent_zero, zero_add]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

theorem constraintsOf_m : (constraintsOf st h wf).m = st.m := constraints_m st h _

/-- **The deployed link claims are the typed ones**, at the statement's own constraints. -/
theorem statement_link (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts) (extras : Array _root_.Flock.Claim)
    (accepts : st.extraClaims points = .ok extras) :
    let S := constraintsOf st h wf
    extras.size = 2 * S.regions.length ∧
      ∀ i : Fin (2 * S.regions.length), IsClaim S extras[i.val]! (link S (linkPoints S points) i) :=
  extraClaims_link _ st wf rfl (constraintsOf_blocksLog st h wf) (constraintsOf_regions st h wf) points two
    (fun p hp => by rw [size p hp, wf.mPts, ← constraintsOf_blocksLog]; rfl) extras accepts

/-- **The two linchecks accept the same messages**, at the statement's own constraints, on a record that answers them:
    the fold returns, since each range's slot type is its circuit's (`SlotOk`). -/
theorem statement_lincheck_iff (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) (zc : ZcOut)
    (ev : Evaluations F128 F128 (constraintsOf st h wf)) (p : _root_.Flock.LincheckProof) (t : _root_.Flock.Transcript)
    (same : Outputs (constraintsOf st h wf) zc ev) (answered : LcAnswered t st.c.kLog p) :
    (∃ out t', _root_.Flock.lincheck st.circuitFold zc p t = .ok (out, t')) ↔
      Hold (checkLincheck lagrange (constraintsOf st h wf) ev (lincheckResponse _ p) (lincheckCoins _ t.rounds t.k)).2 := by
  refine lincheck_accepts_iff _ st.circuitFold zc ev p t (constraints_fold st h _) same answered ?_
  obtain ⟨v, hv⟩ := FlockComplete.JsonRT.fold_ok st h.hk6 slots ((t.rounds[t.k]!).coins.getD 0 0)
    (skipWeights_size zc.z) (ρ := zc.rho.extract 0 (st.c.kLog - 6)) (by
      have := same.ρ_size
      rw [constraintsOf_m] at this
      have := h.hk
      rw [Array.size_extract]
      omega)
  exact ⟨_, FlockLevel3.folded_ok st _ _ _ _ _ v hv⟩

/-- **The three phases of an accepting deployed run**, at the statement's own constraints and link claims. -/
theorem statement_phases (hm : 14 ≤ st.m) (digest cap : ByteArray) (p : _root_.Flock.Proof)
    (t t₁ t₂ t₃ : _root_.Flock.Transcript) (zc : ZcOut) (lc : LcOut) (record : RoundsWF t.rounds)
    (points : Array (Array F128)) (two : points.size = 2) (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (extras : Array _root_.Flock.Claim) (T : F128) (sws : Array Switched)
    (links : st.extraClaims points = .ok extras)
    (first : bindAndZerocheck st.m digest cap p.zerocheck t = .ok (zc, t₁))
    (second : _root_.Flock.lincheck st.circuitFold zc p.lincheck t₁ = .ok (lc, t₂))
    (third : _root_.Flock.ringSwitch st.m (abcClaims st.m st.c.kLog zc lc ++ extras) p.ringSwitches t₂ =
      .ok ((T, sws), t₃)) :
    let S := constraintsOf st h wf
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    let claims := gather q.1 (r.1.cClaim lagrange) (link S (linkPoints S points))
    let k₀ := t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6)
    let b := checkRingSwitch packing S claims (ringSwitchResponse S p.ringSwitches) (ringSwitchCoins S t.rounds k₀)
    r.2.Holds ∧ Hold q.2 ∧ Hold b.2 ∧ T = b.1.total ∧ t₃.rounds = t.rounds ∧ t₃.k = k₀ + S.claims + 1 ∧
      ∃ deployed : Array _root_.Flock.Claim, (∀ k : Fin S.claims, IsClaim S deployed[k.val]! (claims k)) ∧
        sws = (Array.range S.claims).map fun k =>
          ({ gamma := (t.rounds[k₀ + S.claims]!).coins[k]!, rpp := (t.rounds[k₀ + k]!).coins,
             z := deployed[k]!.x.extract 1 deployed[k]!.x.size } : Switched) := by
  intro S
  have m : S.m = st.m := constraintsOf_m st h wf
  rw [← m] at first third hm
  obtain ⟨hx, hl⟩ := statement_link st h wf points two size extras links
  obtain ⟨hz, hq, hb, hT, same, rounds, k, hs⟩ := phases_ringSwitch S hm st.circuitFold (constraints_fold st h _) digest cap p
    t t₁ t₂ t₃ zc lc record first second extras _ hx hl T sws third
  exact ⟨hz, hq, hb, hT, rounds, k, _, same, hs⟩

/-- **One accepting deployed repetition, read by the typed check.** Where `Flock.verifyRep` accepts repetition r of
    table i, on a record whose rounds hold the coins they issued and whose two link points have the statement's
    coordinates, the record has its stream and the proof decodes; then, whatever the typed opening's domain, hashes,
    salts, position reading, root, response and coins, `checkRepetition`'s equations and its product hold on the
    proof's numbers and the stream's coins, and the deployed opening accepted, from the next round, on the typed batched claim's total and the
    switched claims at those coins. That last run is what this statement does not compare. -/
theorem repetition_run (spec : SessionSpec) (sch : _root_.Flock.Schedule) (sess : RunRecord) (i r : ℕ)
    (bytes cap : ByteArray) (hm : 14 ≤ st.m) (record : ∀ s ∈ sess.streams.toList, RoundsWF s.rounds)
    (two : sess.points.size = 2) (size : ∀ p ∈ sess.points.toList, p.size = st.mPts)
    (accepts : _root_.Flock.verifyRep spec (Setup.ofCircuit st) sch sess i r bytes = .ok cap) :
    let S := constraintsOf st h wf
    ∃ (stream : _root_.Flock.StreamRec) (p : _root_.Flock.Proof),
      sess.streams.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r) = some stream ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (2 * S.regions.length)) bytes = .ok p ∧
      ∀ {Digest : Type} [DecidableEq Digest] (ω : ℕ → F128) (node : Digest → Digest → Digest)
        (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F128 → ℕ) (root : List Digest)
        (opening : OpeningResponse Digest F128) (coins : OpeningCoins F128),
        let links := fun j => (link S (linkPoints S sess.points) j).lift
        let m := repetitionResponse S p opening
        let c := repetitionCoins S stream.rounds coins
        let check := checkRepetition lagrange skip pinned packing ω node leaf saltBits low S root links m c
        let ev := (checkZerocheck skip pinned S m.zerocheck c.zerocheck).1
        let claims := gather (checkLincheck lagrange S ev m.lincheck c.lincheck).1 (ev.cClaim lagrange) links
        let batched := (checkRingSwitch packing S claims m.ringSwitch c.ringSwitch).1
        let k₀ := 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6)
        Hold check.2.1 ∧ check.2.2.Holds ∧
          check.1 = checkOpening ω packing.pack low node leaf saltBits S root batched opening coins ∧
          ∃ (deployed : Array _root_.Flock.Claim) (t t' : _root_.Flock.Transcript),
            (∀ k : Fin S.claims, IsClaim S deployed[k.val]! (claims k)) ∧
            t.rounds = stream.rounds ∧ t.k = k₀ + S.claims + 1 ∧
            _root_.Flock.ligerito st.merkle sch batched.total p.cap p.ligerito
              (_root_.Flock.basis ((Array.range S.claims).map fun k =>
                ({ gamma := (stream.rounds[k₀ + S.claims]!).coins[k]!, rpp := (stream.rounds[k₀ + k]!).coins,
                   z := deployed[k]!.x.extract 1 deployed[k]!.x.size } : Switched))) t = .ok ((), t') := by
  intro S
  unfold _root_.Flock.verifyRep at accepts
  dsimp only at accepts
  cases found : Array.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r)
      sess.streams with
  | none => rw [found] at accepts; cases accepts
  | some stream =>
    rw [found] at accepts
    obtain ⟨extras, links, accepts⟩ := ebind_ok accepts
    obtain ⟨p, decoded, accepts⟩ := ebind_ok accepts
    by_cases c : (p.params != _root_.Flock.pcsParams (Setup.ofCircuit st).merkle sch) = true
    · rw [ite_eq_left c] at accepts; obtain ⟨_, h0, _⟩ := ebind_ok accepts; cases h0
    rw [ite_eq_right c] at accepts
    obtain ⟨⟨_, t₄⟩, run, -⟩ := ebind_ok accepts
    rw [StateT.run] at run
    obtain ⟨zc, t₁, first, run⟩ := bind_ok run
    obtain ⟨lc, t₂, second, run⟩ := bind_ok run
    obtain ⟨⟨T, sws⟩, t₃, third, last⟩ := bind_ok run
    obtain ⟨count, -⟩ := statement_link st h wf sess.points two size extras links
    obtain ⟨hz, hq, hb, hT, rounds, k, deployed, same, hs⟩ := statement_phases st h wf hm _ _ p _ t₁ t₂ t₃ zc lc
      (record stream (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))) sess.points two size extras T sws
      links first second third
    refine ⟨stream, p, rfl, ?_, fun ω node leaf saltBits low root opening coins => ?_⟩
    · rw [← count]; exact decoded
    · simp only [lift_self]
      refine ⟨fun e he => ?_, hz, rfl, deployed, t₃, t₄, same, rounds, k, ?_⟩
      · exact (List.mem_append.mp he).elim (hq e) (hb e)
      · rw [hT, hs] at last
        exact last

/-- **An accepted session, read by the typed check**: where `Flock.verify` accepts the statement's one table, the
    record decodes, and `repetition_run`'s hypotheses hold of both repetitions. The record's check gives the coins'
    counts and the link points' shape, the schedule the table's size. -/
theorem verify_run (text : String) (proofs : Array ByteArray)
    (accepts : _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok ()) :
    ∃ (sess : RunRecord) (sch : _root_.Flock.Schedule) (cap : ByteArray),
      _root_.Flock.Record.decode st.spec text = .ok sess ∧ 14 ≤ st.m ∧
      (∀ s ∈ sess.streams.toList, RoundsWF s.rounds) ∧ sess.points.size = 2 ∧
      (∀ p ∈ sess.points.toList, p.size = st.mPts) ∧
      ∀ r < 2, _root_.Flock.verifyRep st.spec (Setup.ofCircuit st) sch sess 0 r proofs[r]! = .ok cap := by
  obtain ⟨sess, sch, cap, decoded, schedule, first, second⟩ := verify_one_ok accepts
  refine ⟨sess, sch, cap, decoded, ?_, decode_roundsWF decoded, (decode_points decoded).1, (decode_points decoded).2,
    fun r hr => ?_⟩
  · have : 22 ≤ st.m := by
      by_contra small
      have refused : _root_.Flock.fast100 st.m = none := by
        unfold _root_.Flock.fast100
        rw [ite_eq_left (by simp; omega)]
        rfl
      rw [show (Setup.ofCircuit st).m = st.m from rfl, refused] at schedule
      cases schedule
    omega
  · interval_cases r
    · exact first
    · exact second

end statement

/-- **The deployed setup checks both well-formedness facts**: a statement either of its row paths returns has them. -/
theorem setup_wf {tags : _root_.Flock.Tags} {circuit pub : ByteArray} {coins : _root_.Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}
    (built : Stmt.setupH tags circuit pub coins tables draw partition program = .ok st ∨
      Stmt.setupHidden tags circuit pub coins tables draw partition program = .ok st) :
    StmtWF st ∧ RegionsWF st :=
  built.elim setupH_wf Discharge.Hidden.setupHidden_wf

end Constructions.FlockTyped.Deployed
