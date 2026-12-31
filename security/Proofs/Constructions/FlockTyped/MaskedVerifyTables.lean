module

public import Proofs.Constructions.FlockTyped.MaskedVerifyEntry
public import Proofs.Constructions.FlockTyped.VerifyTables

/-! **The masked verifier to run** (`maskedVerifyTables`): `maskedVerify` with its costly parts from tables
(`statementParts`) and a form's coefficients stored after every lane round (`Wide.tabulate`). It is the same function
(`maskedVerifyTables_eq`), so what holds of `maskedVerify` holds of it. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (Stmt V)
open Lean (Json)
open FlockSoundness.Refine

theorem Deployed.maskedVerifyReport_tables (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String)
    (proofs : Array ByteArray) :
    maskedVerifyReport st h wf text proofs (statementParts st h wf) Wide.tabulate = maskedVerifyReport st h wf text proofs := by
  have accepts : ∀ points cap zp r s, maskedAccepts (constraintsOf st h wf) points cap zp r s (statementParts st h wf)
      Wide.tabulate = maskedAccepts (constraintsOf st h wf) points cap zp r s := fun points cap zp r s => by
    unfold maskedAccepts maskedCheckAt statementParts
    rw [checkMaskedRepetition_tables lagrange skip pinned packing packing_facts omega hmNode hmLeaf 1536 low _ _
      (statementFold_eq st h wf)]
  simp only [maskedVerifyReport, accepts]

/-- **`maskedVerify`, from the tables**: the masked entry point to run. -/
def maskedVerifyTables (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray) :
    V Unit :=
  maskedVerify p sample record proofs Deployed.statementParts Wide.tabulate

/-- **The verifier run from the tables is `maskedVerify`**, verdict and refusal text. -/
theorem maskedVerifyTables_eq : maskedVerifyTables = (maskedVerify · · · ·) := by
  funext p sample record proofs
  simp only [maskedVerifyTables, maskedVerify, maskedTableCheck, Deployed.maskedVerifyReport_tables]

end Constructions.FlockTyped
