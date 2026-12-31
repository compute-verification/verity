module

public import Proofs.Constructions.FlockTyped.VerifyConverse
public import Proofs.Constructions.FlockTyped.DeployedSetup
public import Proofs.Flock.Soundness.Refine.Salted

/-! **The typed Flock verifier at the wire is the deployed one** (`verifyBytes_iff`): on every record text and proof
files, at a statement under `hm96-sha512/v1` that retains its rounds' bytes and whose ranges have their circuit's slot
types, `verifyBytes` accepts exactly when `Flock.verify` does; at a statement the deployed setup returned, only the two
tag facts remain (`verifyBytes_iff_setup`). The deployed verifier's refinement headline holds of every input
`verifyBytes` accepts (`verifyBytes_refines_hm96`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (Stmt Setup MerkleScheme)

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The typed verifier accepts exactly what the deployed one accepts.** -/
theorem verifyBytes_iff (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true) (text : String)
    (proofs : Array ByteArray) :
    verifyBytes st h wf text proofs = true ↔ _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok () :=
  ⟨verify_of_verifyBytes st h wf slots hms retain text proofs, verifyBytes_of_verify st h wf hms retain text proofs⟩

/-- An input `verifyBytes` accepts has a `fast100` schedule, so m is at least 22. -/
theorem verifyBytes_m {text : String} {proofs : Array ByteArray} (accepts : verifyBytes st h wf text proofs = true) :
    13 ≤ st.m := by
  unfold verifyBytes at accepts
  cases hd : decode st text proofs with
  | none => rw [hd] at accepts; cases accepts
  | some d => have := exec_fast100_ge (decode_some hd).2.1; omega

open Game Model in
/-- **The deployed verifier's refinement headline, for an input `verifyBytes` accepts**:
    `verify_refines_ofCircuit_hm96`'s conclusion, at m's bound read off the accepted input. -/
theorem verifyBytes_refines_hm96 (slots : ∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r)
    (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true) (record : String)
    (proofs : Array ByteArray) (accepts : verifyBytes st h wf record proofs = true) :
    let hm := verifyBytes_m st h wf accepts
    ∃ (sess : _root_.Flock.RunRecord) (sch : _root_.Flock.Schedule) (p₀ p₁ : _root_.Flock.Proof)
      (s₀ s₁ : _root_.Flock.StreamRec) (pend₀ pend₁ : PendL FlockLevel3.GF128 Dig),
      _root_.Flock.Record.decode st.spec record = .ok sess ∧ _root_.Flock.fast100 st.m = some sch ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (Model.extraClaims (stmtOf st h (regionsOf st))
        _root_.Flock.PT_LOCAL st.mPts (ptsOf st.mPts sess.points)).length) proofs[0]! = .ok p₀ ∧
      _root_.Flock.decodeProof (shapeOf (Setup.ofCircuit st) sch (Model.extraClaims (stmtOf st h (regionsOf st))
        _root_.Flock.PT_LOCAL st.mPts (ptsOf st.mPts sess.points)).length) proofs[1]! = .ok p₁ ∧
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString 0) = some s₀ ∧
      sess.streams.find? (fun x => x.name == toString st.spec.tables[0]! ++ toString "/rep" ++ toString 1) = some s₁ ∧
      Plays fOf (Model.repC execArith 0 (stmtOf st h (regionsOf st)) (schedOf sch) hm
          (Model.extraClaims (stmtOf st h (regionsOf st)) _root_.Flock.PT_LOCAL st.mPts (ptsOf st.mPts sess.points)))
        (repMsgs (Setup.ofCircuit st) sch (2 + (Model.extraClaims (stmtOf st h (regionsOf st)) _root_.Flock.PT_LOCAL
          st.mPts (ptsOf st.mPts sess.points)).length) p₀ capDig) (s₀.rounds.toList.map (·.coins)) pend₀ ∧
      Plays fOf (Model.repC execArith 1 (stmtOf st h (regionsOf st)) (schedOf sch) hm
          (Model.extraClaims (stmtOf st h (regionsOf st)) _root_.Flock.PT_LOCAL st.mPts (ptsOf st.mPts sess.points)))
        (repMsgs (Setup.ofCircuit st) sch (2 + (Model.extraClaims (stmtOf st h (regionsOf st)) _root_.Flock.PT_LOCAL
          st.mPts (ptsOf st.mPts sess.points)).length) p₁ capDig) (s₁.rounds.toList.map (·.coins)) pend₁ ∧
      pend₀.verdict (opensOf p₀ p₁ sch) = true ∧ pend₁.verdict (opensOf p₀ p₁ sch) = true ∧
      OpensOKL H512 enc512 leaf512 (capDig p₀.cap) 0 pend₀ (opensOf p₀ p₁ sch) (saltsOf p₀ p₁ sch) ∧
      OpensOKL H512 enc512 leaf512 (capDig p₀.cap) 1 pend₁ (opensOf p₀ p₁ sch) (saltsOf p₀ p₁ sch) :=
  verify_refines_ofCircuit_hm96 st h wf _ hms record proofs
    ((verifyBytes_iff st h wf slots hms retain record proofs).1 accepts)

end statement

/-- **`verifyBytes_iff` at a statement the deployed setup returned**: its well-formedness and slot types are the
    setup's, so only the scheme and the retained rounds remain. -/
theorem verifyBytes_iff_setup {tags : _root_.Flock.Tags} {circuit pub : ByteArray} {coins : _root_.Flock.Coins}
    {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}
    (built : Stmt.setupH tags circuit pub coins tables draw partition program = .ok st ∨
      Stmt.setupHidden tags circuit pub coins tables draw partition program = .ok st)
    (hms : st.merkle = MerkleScheme.hm96Sha512) (retain : st.tags.retainRounds = true) (text : String)
    (proofs : Array ByteArray) :
    verifyBytes st (setup_wf built).1 (setup_wf built).2 text proofs = true ↔
      _root_.Flock.verify st.spec #[Setup.ofCircuit st] text proofs = .ok () :=
  verifyBytes_iff st _ _ (setup_slots built) hms retain text proofs

end Constructions.FlockTyped.Deployed
