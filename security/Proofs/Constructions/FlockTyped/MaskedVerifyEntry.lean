module

public import Proofs.Constructions.FlockTyped.MaskedVerifyEqual
public import Proofs.Constructions.FlockTyped.MaskedVerifyReport
public import Proofs.Constructions.FlockTyped.VerifyPlain
public import Proofs.Constructions.Flock.Masked.Setup

/-! **The typed masked verifier at the masked profile's entry point** (`maskedVerify`), as `verify` is the plain
profile's: at a profile whose tags are the covered form, not wide-leaf, at one table, it returns a verdict exactly when
the deployed entry point does (`maskedVerify_isOk`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (SessionSpec Stmt Setup MerkleScheme)
open Lean (Json)
open FlockArgument FlockSoundness.Refine

/-- The profiles the typed masked verifier covers: the plain one's, not wide-leaf. -/
def MaskedCovered (p : Verity.Flock.Plain.Profile) : Prop :=
  FlockTags p.files.tags ∧ p.files.count ≤ 1 ∧ p.files.tags.wideLeaf = false

section setup
variable {p : Verity.Flock.Plain.Profile} {sample : Json} {spec : SessionSpec} {t : Stmt}

theorem masked_wf (hT : MaskedCovered p) (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) :
    StmtWF t ∧ RegionsWF t :=
  FlockSoundness.Discharge.HiddenExec.setupHidden_wf (Masked.masked_setupHidden hT.1 hT.2.1 hs).1

/-- What the equality asks of the statement masked setup returns. -/
theorem masked_facts (hT : MaskedCovered p) (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) :
    (∀ r ∈ t.c.ranges.toList, FlockComplete.JsonRT.SlotOk t.c r) ∧ t.merkle = MerkleScheme.hm96Sha512 ∧
      t.tags.retainRounds = true ∧ t.wideLeaf = false := by
  obtain ⟨built, -, -⟩ := Masked.masked_setupHidden hT.1 hT.2.1 hs
  have tags := FlockSoundness.Discharge.HiddenExec.setupHidden_tags built
  have forms : FlockTags (Verity.Flock.Masked.tags p.files) := Masked.masked_tags hT.1
  have same : FlockSoundness.Discharge.ZkExec.zkTags (FlockSoundness.Discharge.Recursion.Witness.toExec p.files) = Verity.Flock.Masked.tags p.files :=
    rfl
  rw [same] at built tags
  refine ⟨Deployed.setup_slots (Or.inr built), FlockSoundness.Discharge.HiddenExec.setupHidden_hm96 forms.leaf built, ?_, ?_⟩
  · rw [tags]; exact forms.retain
  · unfold Stmt.wideLeaf; rw [tags]; exact hT.2.2

end setup

/-- The table's check: `maskedVerifyBytes`, naming the test that refuses, at a covered profile; a refusal at any other. -/
def maskedTableCheck (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray)
    (parts : Deployed.StatementParts := fun _ _ _ => plainParts Deployed.lagrange Deployed.packing _)
    (keep : ∀ {k}, Wide (Affine _root_.Flock.F128 k) → Wide (Affine _root_.Flock.F128 k) := id) :
    _root_.Flock.V Unit :=
  if hT : FlockTags p.files.tags ∧ p.files.count ≤ 1 ∧ p.files.tags.wideLeaf = false then
    let wf := masked_wf hT hs
    Deployed.maskedVerifyReport t wf.1 wf.2 record proofs (parts t wf.1 wf.2) keep
  else throw "a profile this verifier does not cover: its tags are not hidden-output hm96 rows and leaves, untyped, \
    flat and with retained rounds, or are wide-leaf, or it has more than one table"

/-- **The typed masked verifier's entry point**: the deployed entry point's sample check, its setup, the table's check
    and the deployed command's refusals after it, in that order. `parts` and `keep` say how the check computes its
    costly parts. -/
def maskedVerify (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray)
    (parts : Deployed.StatementParts := fun _ _ _ => plainParts Deployed.lagrange Deployed.packing _)
    (keep : ∀ {k}, Wide (Affine _root_.Flock.F128 k) → Wide (Affine _root_.Flock.F128 k) := id) :
    _root_.Flock.V Unit :=
  if !Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) then
    throw "different sample"
  else
    match hs : Verity.Flock.Masked.setup p sample with
    | .error e => throw e
    | .ok (spec, t) => do
      maskedTableCheck p sample spec t hs record proofs parts keep
      Verity.Flock.Plain.afterWith true Verity.Flock.Masked.tags
        (fun c i => _root_.Flock.PortRoots.checkOf c (Verity.Flock.Masked.tags i) i.publicFile) p sample t record

/-- At a covered profile, the table's check and the deployed one return a verdict together. -/
theorem maskedTableCheck_isOk (p : Verity.Flock.Plain.Profile)
    (sample : Json) (spec : SessionSpec) (t : Stmt) (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t))
    (record : String) (proofs : Array ByteArray) (covered : MaskedCovered p) :
    (maskedTableCheck p sample spec t hs record proofs).isOk =
      (_root_.Flock.Zk.verify spec #[Setup.ofCircuit t] record proofs).isOk := by
  unfold maskedTableCheck
  split
  · rename_i hT
    rw [Deployed.maskedVerifyReport_isOk]
    obtain ⟨slots, hms, retain, narrow⟩ := masked_facts hT hs
    obtain rfl := (Masked.masked_setupHidden hT.1 hT.2.1 hs).2.1
    have iff := Deployed.maskedVerifyBytes_iff t (masked_wf hT hs).1 (masked_wf hT hs).2 slots hms retain
      narrow record proofs
    cases hb : Deployed.maskedVerifyBytes t (masked_wf hT hs).1 (masked_wf hT hs).2 record proofs
    · cases hv : _root_.Flock.Zk.verify t.spec #[Setup.ofCircuit t] record proofs with
      | error => rfl
      | ok u => exact absurd (iff.2 hv) (by simp [hb])
    · rw [iff.1 hb]; rfl
  · contradiction

/-- **The typed masked entry point returns a verdict exactly when the deployed one does**, at a covered profile. -/
theorem maskedVerify_isOk (p : Verity.Flock.Plain.Profile)
    (sample : Json) (record : String) (proofs : Array ByteArray) (covered : MaskedCovered p) :
    (maskedVerify p sample record proofs).isOk = (Verity.Flock.Masked.verify p sample record proofs).isOk := by
  unfold maskedVerify Verity.Flock.Masked.verify Verity.Flock.Plain.verifyWith
  have same : ∀ x, Verity.Flock.Plain.setupWith true Verity.Flock.Masked.tags p sample = x ↔
      Verity.Flock.Masked.setup p sample = x := fun _ => Iff.rfl
  cases hsame : Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample))
  · rfl
  · simp only [Bool.not_true, Bool.false_eq_true, ite_false]
    split
    · rename_i e hs
      rw [(same _).2 hs]; rfl
    · rename_i spec t hs
      rw [(same _).2 hs]
      exact isOk_bind_unit (maskedTableCheck_isOk p sample spec t hs record proofs covered)

end Constructions.FlockTyped
