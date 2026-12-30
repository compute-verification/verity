import Proofs.Constructions.FlockTyped.MaskedVerifyEntry
import Proofs.Constructions.FlockTyped.VerifyTables

/-! **The masked verifier to run** (`maskedVerifyTables`): `maskedVerify` with each repetition's check computed from
tables (`tableParts`, `laneClaimTables`), its folded row from the statement's slots (`statementFold`). It is the same function (`maskedVerifyTables_eq`), so what holds of `maskedVerify`
holds of it. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open _root_.Flock (F128 SessionSpec Stmt StreamRec V)
open _root_.Flock.Zk (ZkProof)
open Lean (Json)
open FlockArgument FlockSoundness.Refine

namespace Deployed

/-- `maskedAccepts`, from the tables. -/
def maskedAcceptsTables (S : Constraints) (row : RowFold F128 S) (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (s : StreamRec) : Bool :=
  let v := checkMaskedRepetition lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau 1536
    innerPoint low S r cap.toList (link S (linkPoints S points)) (maskedResponse S zp) (maskedCoins S s.rounds)
    (maskedOpenings S zp) (tableParts packing S row) laneClaimTables
  v.2 && decide (Hold v.1)

theorem maskedAcceptsTables_eq (S : Constraints) (row : RowFold F128 S) (is : row = foldedRow lagrange S)
    (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ) (s : StreamRec) :
    maskedAcceptsTables S row points cap zp r s = maskedAccepts S points cap zp r s := by
  unfold maskedAcceptsTables maskedAccepts maskedCheckAt
  rw [checkMaskedRepetition_tables lagrange skip pinned packing packing_facts omega hmNode hmLeaf 1536 low S row is
    _root_.Flock.Zk.PAD_C hmTau innerPoint]

/-- `maskedVerifyReport`, from the tables. -/
def maskedVerifyReportTables (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) :
    V Unit :=
  let S := constraintsLate st h wf
  let row := statementFold st h wf (sideOf st (slotRowA st) st.da) (sideOf st (slotRowB st) st.db)
  match maskedDecode st text proofs with
  | none => throw "refused by the decode"
  | some d => do
    let cap := d.p₀.proof.cap
    require "oneTable" (oneTable st)
    require "coinsKeyed" (coinsKeyed st)
    require "publicsAccepted" (publicsAccepted st d.sess)
    require "proofsHashed" (proofsHashed st d.sess proofs)
    maskedRepetitionReport st d.sch S cap d.p₀ 0 d.s₀
    require "capCommitted" (capCommitted d.sess d.p₀.proof)
    maskedRepetitionReport st d.sch S cap d.p₁ 1 d.s₁
    require "sameCap" (sameCap d.p₀.proof d.p₁.proof)
    require "maskedAccepts of repetition 0" (maskedAcceptsTables S row d.sess.points cap d.p₀ 0 d.s₀)
    require "maskedAccepts of repetition 1" (maskedAcceptsTables S row d.sess.points cap d.p₁ 1 d.s₁)

theorem maskedVerifyReportTables_eq (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String)
    (proofs : Array ByteArray) :
    maskedVerifyReportTables st h wf text proofs = maskedVerifyReport st h wf text proofs := by
  have accepts := maskedAcceptsTables_eq _ _ (statementFold_eq st h wf)
  simp only [maskedVerifyReportTables, accepts]
  rw [constraintsLate_eq]
  rfl

end Deployed

/-- `maskedTableCheck`, from the tables. -/
def maskedTableCheckTables (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray) : V Unit :=
  if hT : FlockTags p.files.tags ∧ p.files.count ≤ 1 ∧ p.files.tags.wideLeaf = false then
    Deployed.maskedVerifyReportTables t (masked_wf hT hs).1 (masked_wf hT hs).2 record proofs
  else throw "a profile this verifier does not cover: its tags are not hidden-output hm96 rows and leaves, untyped, \
    flat and with retained rounds, or are wide-leaf, or it has more than one table"

theorem maskedTableCheckTables_eq (p : Verity.Flock.Plain.Profile) (sample : Json) (spec : SessionSpec) (t : Stmt)
    (hs : Verity.Flock.Masked.setup p sample = .ok (spec, t)) (record : String) (proofs : Array ByteArray) :
    maskedTableCheckTables p sample spec t hs record proofs = maskedTableCheck p sample spec t hs record proofs := by
  simp only [maskedTableCheckTables, maskedTableCheck, Deployed.maskedVerifyReportTables_eq]

/-- **`maskedVerify`, from the tables**: the masked entry point to run. -/
def maskedVerifyTables (p : Verity.Flock.Plain.Profile) (sample : Json) (record : String) (proofs : Array ByteArray) :
    V Unit :=
  if !Verity.Flock.Plain.sameSample (_root_.Flock.Witness.recordDraw record) (some (_root_.Flock.norm sample)) then
    throw "different sample"
  else
    match hs : Verity.Flock.Masked.setup p sample with
    | .error e => throw e
    | .ok (spec, t) => do
      maskedTableCheckTables p sample spec t hs record proofs
      Verity.Flock.Plain.afterWith true Verity.Flock.Masked.tags
        (fun c i => _root_.Flock.PortRoots.checkOf c (Verity.Flock.Masked.tags i) i.publicFile) p sample t record

/-- **The verifier run from the tables is `maskedVerify`**, verdict and refusal text. -/
theorem maskedVerifyTables_eq : maskedVerifyTables = maskedVerify := by
  funext p sample record proofs
  simp only [maskedVerifyTables, maskedVerify, maskedTableCheckTables_eq]
  rfl

end Constructions.FlockTyped
