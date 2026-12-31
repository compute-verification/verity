module

public import Proofs.Constructions.FlockTyped.VerifyEqual
public import Proofs.Constructions.FlockTyped.VerifyReport
public import Proofs.Constructions.Flock.Statement.Flock
public import Proofs.Constructions.Flock.Statement.Premises

/-! **The typed verifier at the plain profile's entry point** (`verify`): what the deployed entry point
(`Verity.Flock.Plain.verify`) takes, the profile, the sample, the record text and the proof files, with `verifyBytes`
as its check, and the deployed command's refusals after it. At a profile whose tags are the covered form at one table
it returns a verdict exactly when the deployed entry point does (`verify_isOk`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (SessionSpec Stmt Setup MerkleScheme)
open Lean (Json)
open FlockArgument FlockSoundness.Refine

/-- The table's check: `verifyBytes`, naming the test that refuses (`verifyReport`), its well-formedness read off the setup's success, at a profile whose tags are the
    covered form (`FlockTags`: hidden outputs, `hm96` rows and leaves, untyped, flat, retained rounds) at one table; a
    refusal at any other profile. -/
def tableCheck (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Plain.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray)
    (parts : Deployed.StatementParts := fun _ _ _ => plainParts Deployed.lagrange Deployed.packing _) :
    _root_.Flock.V Unit :=
  if hT : FlockTags p.files.tags ∧ p.files.count ≤ 1 then
    let wf := plain_wf hT.1.hidden hT.1.hm96 hT.2 hs
    Deployed.verifyReport t wf.1 wf.2 record proofs (parts t wf.1 wf.2)
  else throw "a profile this verifier does not cover: its tags are not hidden-output hm96 rows and leaves, untyped, \
    flat and with retained rounds, or it has more than one table"

/-- **The typed verifier's entry point**: the deployed entry point's sample check, its setup, the table's check and the
    deployed command's refusals after it, in that order. It refuses some profiles the deployed entry point admits:
    unsalted SHA-512 leaves on a hidden-output statement without `--zk`, and statements with public outputs; both
    refuse statements without retained rounds. `parts` says how the check computes its costly parts. -/
def verify (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray)
    (parts : Deployed.StatementParts := fun _ _ _ => plainParts Deployed.lagrange Deployed.packing _) :
    _root_.Flock.V Unit :=
  if !Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) then
    throw "different sample"
  else
    match hs : Verity.Flock.Plain.setup p sample with
    | .error e => throw e
    | .ok (spec, t) => do
      tableCheck p sample spec t hs record proofs parts
      Verity.Flock.Plain.afterWith false (fun i => i.tags) (fun _ _ => pure ()) p sample t record

theorem isOk_bind_unit {x y : _root_.Flock.V Unit} {f : Unit → _root_.Flock.V Unit} (h : x.isOk = y.isOk) :
    (x >>= f).isOk = (y >>= f).isOk := by
  cases x <;> cases y <;> simp_all [Except.isOk, Except.toBool, bind, Except.bind]

/-- At the covered form, the table's check and the deployed one return a verdict together. -/
theorem tableCheck_isOk (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Plain.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray)
    (covered : FlockTags p.files.tags ∧ p.files.count ≤ 1) :
    (tableCheck p sample spec t hs record proofs).isOk =
      (_root_.Flock.verify spec #[Setup.ofCircuit t] record proofs).isOk := by
  unfold tableCheck
  split
  · rename_i hT
    rw [Deployed.verifyReport_isOk]
    obtain ⟨built, rfl⟩ := setupHidden_of_plain hT.1.hidden hT.1.hm96 hT.2 hs
    have hms := plain_hm96 hT.1.hidden hT.1.hm96 hT.2 hT.1.leaf hs
    have retain : t.tags.retainRounds = true := by
      rw [FlockSoundness.Discharge.Hidden.setupHidden_tags built]; exact hT.1.retain
    have iff := Deployed.verifyBytes_iff t (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).1
      (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).2 (Deployed.setup_slots (Or.inr built)) hms retain record proofs
    cases hb : Deployed.verifyBytes t (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).1
      (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).2 record proofs
    · cases hv : _root_.Flock.verify t.spec #[Setup.ofCircuit t] record proofs with
      | error => rfl
      | ok u => exact absurd (iff.2 hv) (by simp [hb])
    · rw [iff.1 hb]; rfl
  · contradiction

/-- **The typed entry point returns a verdict exactly when the deployed one does**, at a profile whose tags are the
    covered form at one table. -/
theorem verify_isOk (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray)
    (covered : FlockTags p.files.tags ∧ p.files.count ≤ 1) :
    (verify p sample record proofs).isOk = (Verity.Flock.Plain.verify p sample record proofs).isOk := by
  rw [Verity.Flock.Plain.verify_eq]
  unfold verify Verity.Flock.Plain.verifyWith
  have same : ∀ x, Verity.Flock.Plain.setupWith false (fun i => i.tags) p sample = x ↔
      Verity.Flock.Plain.setup p sample = x := fun _ => Iff.rfl
  cases hsame : Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample))
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ite_false]
    split
    · rename_i e hs
      rw [(same _).2 hs]; rfl
    · rename_i spec t hs
      rw [(same _).2 hs]
      exact isOk_bind_unit (tableCheck_isOk p sample spec t hs record proofs covered)

end Constructions.FlockTyped
