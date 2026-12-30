import Proofs.Constructions.FlockTyped.DeployedSessionConverse
import Proofs.Flock.Soundness.Refine.Salted

/-! **The old soundness theorem through the converse.** Where the typed check of one repetition holds over a coin
array c, the deployed `verifyRep` accepts the proof on every record that carries the repetition's stream, decodes
the proof with the pinned parameters and the committed `root_B`, and whose stream's rounds are c's, retain the bytes
the verifier frames and are all consumed (`repetition_verifyRep`, through `RunsW` and `verifyRep_of_checks`). Then
`rep_refines`, the old tree's statement about an accepting `verifyRep` that `verify_refines_hm96` and the extractor
compose, holds of that record (`repetition_refines`): the model's compiled repetition, played with the proof's
messages and every coin of the stream, accepts at the proof's openings, its caps the proof's, its requests through the
deployed Merkle checks. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Game FlockSoundness.Accounting Verity
open _root_.Flock (F128 Setup RunRecord SessionSpec StreamRec MerkleScheme)
open _root_.Flock.RecAlgebra (Fits)

section statement
variable (st : _root_.Flock.Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The typed check of one repetition makes the deployed `verifyRep` accept**, on every record that carries the
    stream, decodes the proof with the pinned parameters and `root_B`, and whose stream's rounds fit c with the bytes
    the verifier frames, hold the coins they issued and are all consumed. -/
theorem repetition_verifyRep (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (Answered : ℕ → Array (Array F128) → ℕ → Prop) (converse : OpeningConverse Answered)
    (p : _root_.Flock.Proof) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128)
    (shape : Shape (constraintsOf st h wf).m p.cap p.ligerito) (c : Array (Array F128))
    (counts : PhaseCoins st.m st.c.kLog (constraintsOf st h wf).claims c 0)
    (answered : Answered (constraintsOf st h wf).m c (openingStart (constraintsOf st h wf)))
    (spec : SessionSpec) (i r : ℕ) :
    let S := constraintsOf st h wf
    let links := fun j => (link S (linkPoints S points) j).lift
    let check := checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (p.cap.toList.map root)
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S (coinRounds c) (openingCoins S.m (coinRounds c) (openingStart S)))
    p.zerocheck.finalC = (zcAt S p (coinRounds c)).1.c → Hold check.2.1 → check.2.2.Holds →
      Hold (check.1 (openingsOf S.m word p.ligerito)).1 → (check.1 (openingsOf S.m word p.ligerito)).2 = true →
      ∃ (extras : Array _root_.Flock.Claim) (F : ℕ → ByteArray), st.extraClaims points = .ok extras ∧
        ∀ (sess : RunRecord) (stream : StreamRec) (bytes : ByteArray), sess.points = points →
          sess.streams.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r) =
            some stream →
          _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) bytes = .ok p →
          (p.params != _root_.Flock.pcsParams st.merkle sch) = false →
          (p.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[i]!) = true →
          Fits c F stream.rounds 0 (openingEnd S.m (openingStart S)) → RoundsWF stream.rounds →
          stream.rounds.size = openingEnd S.m (openingStart S) →
          _root_.Flock.verifyRep spec (Setup.ofCircuit st) sch sess i r bytes =
            .ok (p.cap.foldl (· ++ ·) ByteArray.empty) := by
  intro S links check sent hq hz ho hb
  obtain ⟨extras, hx, -, run⟩ := repetition_runs st h wf slots region_bytes hms sch fast Answered converse p points two
    size count slices shape c counts answered sent hq hz ho hb
  obtain ⟨P', F, hF⟩ := run (_root_.Flock.Transcript.init #[] (spec.domain spec.tables[i]! r).toUTF8).pending
  refine ⟨extras, F, hx, fun sess stream bytes hp found decoded params rootB fits record consumed => ?_⟩
  subst hp
  exact verifyRep_of_checks spec (Setup.ofCircuit st) sch sess i r bytes stream extras p _ found hx decoded params
    (hF stream.rounds fits record) consumed.symm rootB

/-- **`rep_refines` on a repetition the typed check accepts.** On the records of `repetition_verifyRep`, the model's
    compiled repetition at the statement `stmtOf st` and its extra claims at the record's link points, played with the
    proof's messages and every coin of the stream, accepts at the proof's openings; its caps are the proof's, and its
    requests passed the deployed Merkle checks. -/
theorem repetition_refines (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (region_bytes : FlockVBridge.Family.RegionBytes st) (hms : st.merkle = MerkleScheme.hm96Sha512)
    (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (Answered : ℕ → Array (Array F128) → ℕ → Prop) (converse : OpeningConverse Answered)
    (p : _root_.Flock.Proof) (points : Array (Array F128)) (two : points.size = 2)
    (size : ∀ p ∈ points.toList, p.size = st.mPts)
    (count : p.ringSwitches.size = (constraintsOf st h wf).claims)
    (slices : ∀ k < (constraintsOf st h wf).claims, (p.ringSwitches[k]!).size = 128)
    (shape : Shape (constraintsOf st h wf).m p.cap p.ligerito) (c : Array (Array F128))
    (counts : PhaseCoins st.m st.c.kLog (constraintsOf st h wf).claims c 0)
    (answered : Answered (constraintsOf st h wf).m c (openingStart (constraintsOf st h wf)))
    (spec : SessionSpec) (i r : ℕ) (hm : 13 ≤ st.m) {D : Type} :
    let S := constraintsOf st h wf
    let links := fun j => (link S (linkPoints S points) j).lift
    let check := checkRepetition lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (p.cap.toList.map root)
      links (repetitionResponse S p (openingResponse S.m p.ligerito))
      (repetitionCoins S (coinRounds c) (openingCoins S.m (coinRounds c) (openingStart S)))
    let S₀ := stmtOf st h (regionsOf st)
    let extra := Model.extraClaims S₀ _root_.Flock.PT_LOCAL st.mPts (ptsOf st.mPts points)
    p.zerocheck.finalC = (zcAt S p (coinRounds c)).1.c → Hold check.2.1 → check.2.2.Holds →
      Hold (check.1 (openingsOf S.m word p.ligerito)).1 → (check.1 (openingsOf S.m word p.ligerito)).2 = true →
      ∃ (extras : Array _root_.Flock.Claim) (F : ℕ → ByteArray), st.extraClaims points = .ok extras ∧
        ∀ (sess : RunRecord) (stream : StreamRec) (bytes : ByteArray), sess.points = points →
          sess.streams.find? (fun x => x.name == toString spec.tables[i]! ++ toString "/rep" ++ toString r) =
            some stream →
          _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch extras.size) bytes = .ok p →
          (p.params != _root_.Flock.pcsParams st.merkle sch) = false →
          (p.cap.foldl (· ++ ·) ByteArray.empty == sess.rootB[i]!) = true →
          Fits c F stream.rounds 0 (openingEnd S.m (openingStart S)) →
          (∀ s ∈ sess.streams.toList, RoundsWF s.rounds) →
          stream.rounds.size = openingEnd S.m (openingStart S) →
          ∀ (capD : Array ByteArray → Cap D) (o : Opens FlockLevel3.GF128 D),
            (∀ ℓ < sch.levels.size, ∀ j < (sch.levels.getD ℓ default).q,
              (o r ℓ j).1 = ((openAt p.ligerito (sch.levels.size - 1) ℓ).1)[j]!.toList.map fOf) →
            ∃ pend : PendL FlockLevel3.GF128 D,
              Plays fOf (Model.repC execArith r S₀ (schedOf sch) hm extra)
                (repMsgs (Setup.ofCircuit st) sch (2 + extra.length) p capD)
                (stream.rounds.toList.map (·.coins)) pend ∧
              pend.caps = (List.range (sch.levels.size - 1)).map (fun j => capD p.ligerito.recursiveCaps[j]!) ∧
              (∀ req ∈ pend.reqs, ReqOK st.merkle sch p.cap p.ligerito req) ∧ pend.verdict o = true := by
  intro S links check S₀ extra sent hq hz ho hb
  obtain ⟨extras, F, hx, accepts⟩ := repetition_verifyRep st h wf slots region_bytes hms sch fast Answered converse p
    points two size count slices shape c counts answered spec i r sent hq hz ho hb
  refine ⟨extras, F, hx, fun sess stream bytes hp found decoded params rootB fits record consumed capD o ho' => ?_⟩
  have wf₀ : RoundsWF stream.rounds := record stream (Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some found))
  have yes := accepts sess stream bytes hp found decoded params rootB fits wf₀ consumed
  subst hp
  have h15 : 15 ≤ st.m := by have := exec_fast100_ge fast; omega
  obtain ⟨hdim, hsm⟩ := fast100_dims st.m sch fast
  have hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default) := fun i hi =>
    fast100_level st.m sch fast _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  have hα1 : ∀ i < sch.levels.size, ceilLog2 (sch.levels.getD i default).q ≠ 1 := fun i hi =>
    fast100_alpha st.m sch fast _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  obtain ⟨stream', p', found', decoded', -, -, -, -, rest⟩ := rep_refines (D := D) spec (Setup.ofCircuit st) S₀ hm h15 sch rfl rfl
    (ofCircuit_fold st h _) extra sess (ofCircuit_extra st h wf sess.points two size) hdim hlv hα1 hsm record i r
    bytes _ yes
  have es : stream' = stream := Option.some.inj (found'.symm.trans found)
  subst es
  have elen : extra.length = extras.size := ((ofCircuit_extra st h wf sess.points two size) extras hx).1.symm
  rw [elen] at decoded'
  have ep : p' = p := Except.ok.inj (decoded'.symm.trans decoded)
  subst ep
  exact rest capD o ho'

end statement

end Constructions.FlockTyped.Deployed
