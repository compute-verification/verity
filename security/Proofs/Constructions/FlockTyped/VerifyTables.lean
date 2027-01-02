module

public import Proofs.Constructions.FlockTyped.FoldedSides
public import Proofs.Constructions.FlockTyped.SessionTablesLaw
public import Proofs.Constructions.FlockTyped.MaskedVerifyReport

/-! Both table optimizations preserve the entire result of the file
check, including the first failed test and its diagnostic. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 Stmt)
open FlockSoundness.Refine

/-- `foldedRow` at a statement's constraints, from its two sides. -/
def statementFold (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (a b : Side) : RowFold F128 (constraintsOf st h wf) :=
  fun z ρ α β r => foldedRowSides lagrange st.c.kLog a b st.pin z ((constraintsOf st h wf).inner ρ) α β r

theorem statementFold_eq (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) :
    statementFold st h wf (sideOf st (slotRowA st) st.da) (sideOf st (slotRowB st) st.db) =
      foldedRow lagrange (constraintsOf st h wf) := by
  funext z ρ α β r
  exact foldedRowSides_eq lagrange (constraintsOf st h wf) _ _ rfl rfl z ρ α β r

/-- **A statement's parts from tables.** -/
def statementParts : StatementParts := fun st h wf =>
  tableParts packing _ (statementFold st h wf (sideOf st (slotRowA st) st.da) (sideOf st (slotRowB st) st.db))

theorem verifyReport_tables (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) :
    verifyReport st h wf text proofs (statementParts st h wf) = verifyReport st h wf text proofs := by
  simp only [verifyReport, typedAccepts, statementParts, equations_tables lagrange skip pinned packing packing_facts omega
    hmNode hmLeaf 1536 low _ _ (statementFold_eq st h wf)]

theorem maskedVerifyReport_tables (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String)
    (proofs : Array ByteArray) :
    maskedVerifyReport st h wf text proofs (statementParts st h wf) Wide.tabulate = maskedVerifyReport st h wf text proofs := by
  have accepts : ∀ points cap zp r s, maskedAccepts (constraintsOf st h wf) points cap zp r s (statementParts st h wf)
      Wide.tabulate = maskedAccepts (constraintsOf st h wf) points cap zp r s := fun points cap zp r s => by
    unfold maskedAccepts maskedCheckAt statementParts
    rw [checkMaskedRepetition_tables lagrange skip pinned packing packing_facts omega hmNode hmLeaf 1536 low _ _
      (statementFold_eq st h wf)]
  simp only [maskedVerifyReport, accepts]

end Constructions.FlockTyped.Deployed
