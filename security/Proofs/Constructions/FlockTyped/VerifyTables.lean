import Proofs.Constructions.FlockTyped.FoldedSides
import Proofs.Constructions.FlockTyped.SessionTablesLaw
import Proofs.Constructions.FlockTyped.VerifyPlain

/-! **The plain verifier to run** (`verifyTables`): `verify` with the typed check computed from tables
(`tableParts`), its folded row from the statement's slots (`statementFold`). It is the same function
(`verifyTables_eq`), so what holds of `verify` holds of it. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (F128 SessionSpec Stmt V)
open Lean (Json)
open FlockArgument FlockSoundness.Refine

namespace Deployed

/-- `constraintsOf`, its rows' sides built only where a row is read, which the checks from the tables never do. -/
def constraintsLate (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) : Constraints where
  kLog := st.c.kLog
  blocksLog := st.m - st.c.kLog
  six := h.hk6
  rowsA := fun i => statementRow st.c.kLog (sideOf st (slotRowA st) st.da) i
  rowsB := fun i => statementRow st.c.kLog (sideOf st (slotRowB st) st.db) i
  pin := ⟨st.pin, h.pin⟩
  regions := st.regions.toList.pmap (region st.c.kLog (st.m - st.c.kLog)) wf.regions

theorem constraintsLate_eq (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) : constraintsLate st h wf = constraintsOf st h wf := rfl

/-- `foldedRow` at a statement's constraints, from its two sides. -/
def statementFold (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (a b : Side) : RowFold F128 (constraintsLate st h wf) :=
  fun z ρ α β r => foldedRowSides lagrange st.c.kLog a b st.pin z ((constraintsLate st h wf).inner ρ) α β r

theorem statementFold_eq (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) :
    statementFold st h wf (sideOf st (slotRowA st) st.da) (sideOf st (slotRowB st) st.db) =
      foldedRow lagrange (constraintsLate st h wf) := by
  funext z ρ α β r
  exact foldedRowSides_eq lagrange (constraintsLate st h wf) _ _ rfl rfl z ρ α β r

/-- `typedAccepts`, from the tables. -/
def typedAcceptsTables (S : Constraints) (row : RowFold F128 S) (d : Decoded) : Bool :=
  let r := equations lagrange skip pinned packing omega hmNode hmLeaf 1536 low S (sessionResponse S d.p₀ d.p₁)
    (sessionCoins S d.sess.points d.s₀.rounds d.s₁.rounds) (tableParts packing S row)
  decide (Hold r.1 ∧ (∀ q ∈ r.2.1, q.Holds) ∧ r.2.2 = true)

theorem typedAcceptsTables_eq (S : Constraints) (row : RowFold F128 S) (is : row = foldedRow lagrange S) (d : Decoded) :
    typedAcceptsTables S row d = typedAccepts S d := by
  unfold typedAcceptsTables typedAccepts
  rw [equations_tables lagrange skip pinned packing packing_facts omega hmNode hmLeaf 1536 low S row is]

/-- `verifyReport`, from the tables. -/
def verifyReportTables (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) : V Unit :=
  let S := constraintsLate st h wf
  match decode st text proofs with
  | none => throw "refused by the decode"
  | some d => do
    require "oneTable" (oneTable st)
    require "publicsAccepted" (publicsAccepted st d.sess)
    require "proofsHashed" (proofsHashed st d.sess proofs)
    repetitionReport st d.sch S d.p₀.cap d.p₀ 0 d.s₀
    require "capCommitted" (capCommitted d.sess d.p₀)
    repetitionReport st d.sch S d.p₀.cap d.p₁ 1 d.s₁
    require "sameCap" (sameCap d.p₀ d.p₁)
    require "typedAccepts" (typedAcceptsTables S
      (statementFold st h wf (sideOf st (slotRowA st) st.da) (sideOf st (slotRowB st) st.db)) d)

theorem verifyReportTables_eq (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) :
    verifyReportTables st h wf text proofs = verifyReport st h wf text proofs := by
  have accepts := typedAcceptsTables_eq _ _ (statementFold_eq st h wf)
  simp only [verifyReportTables, accepts]
  rw [constraintsLate_eq]
  rfl

end Deployed

/-- `tableCheck`, from the tables. -/
def tableCheckTables (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Plain.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray) : V Unit :=
  if hT : FlockTags p.files.tags ∧ p.files.count ≤ 1 then
    Deployed.verifyReportTables t (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).1 (plain_wf hT.1.hidden hT.1.hm96 hT.2 hs).2
      record proofs
  else throw "a profile this verifier does not cover: its tags are not hidden-output hm96 rows and leaves, untyped, \
    flat and with retained rounds, or it has more than one table"

theorem tableCheckTables_eq (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Plain.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray) :
    tableCheckTables p sample spec t hs record proofs = tableCheck p sample spec t hs record proofs := by
  simp only [tableCheckTables, tableCheck, Deployed.verifyReportTables_eq]

/-- **`verify`, from the tables**: the plain entry point to run. -/
def verifyTables (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray) : V Unit :=
  if !Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) then
    throw "different sample"
  else
    match hs : Verity.Flock.Plain.setup p sample with
    | .error e => throw e
    | .ok (spec, t) => do
      tableCheckTables p sample spec t hs record proofs
      Verity.Flock.Plain.afterWith false (fun i => i.tags) (fun _ _ => pure ()) p sample t record

/-- **The verifier run from the tables is `verify`**, verdict and refusal text. -/
theorem verifyTables_eq : verifyTables = verify := by
  funext p sample record proofs
  simp only [verifyTables, verify, tableCheckTables_eq]
  rfl

end Constructions.FlockTyped
