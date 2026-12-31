module

public import Proofs.Constructions.FlockTyped.MaskedVerify
public import Proofs.Constructions.FlockTyped.VerifyReport

/-! **`maskedVerifyBytes` with the name of the first test that refuses** (`maskedVerifyReport`), as `verifyReport` is
`verifyBytes`'s. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine
open _root_.Flock (F128 Stmt StreamRec Schedule V)
open _root_.Flock.Zk (ZkProof)

/-- `maskedRepetitionPasses`, test by test. -/
def maskedRepetitionReport (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (s : StreamRec) : V Unit := do
  require s!"paramsPinned of repetition {r}" (paramsPinned st sch zp.proof)
  require s!"rootSized of repetition {r}" (rootSized zp)
  require s!"MaskedShaped of repetition {r}" (decide (MaskedShaped S zp cap))
  require s!"maskedFramed of repetition {r}" (maskedFramed st sch S zp r s)

theorem maskedRepetitionReport_isOk (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray) (zp : ZkProof)
    (r : ℕ) (s : StreamRec) :
    (maskedRepetitionReport st sch S cap zp r s).isOk = maskedRepetitionPasses st sch S cap zp r s := by
  simp only [maskedRepetitionReport, maskedRepetitionPasses, andThen_isOk, require_isOk, Bool.and_assoc]

/-- `maskedVerifyBytes`, test by test. -/
def maskedVerifyReport (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray)
    (parts : CheckParts F128 (constraintsOf st h wf) := plainParts lagrange packing _)
    (keep : ∀ {k}, Wide (Affine F128 k) → Wide (Affine F128 k) := id) : V Unit :=
  let S := constraintsOf st h wf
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
    require "maskedAccepts of repetition 0" (maskedAccepts S d.sess.points cap d.p₀ 0 d.s₀ parts keep)
    require "maskedAccepts of repetition 1" (maskedAccepts S d.sess.points cap d.p₁ 1 d.s₁ parts keep)

/-- **The report returns exactly where `maskedVerifyBytes` accepts.** -/
theorem maskedVerifyReport_isOk (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) :
    (maskedVerifyReport st h wf text proofs).isOk = maskedVerifyBytes st h wf text proofs := by
  unfold maskedVerifyReport maskedVerifyBytes
  cases maskedDecode st text proofs with
  | none => rfl
  | some d => simp only [andThen_isOk, require_isOk, maskedRepetitionReport_isOk, Bool.and_assoc]

end Constructions.FlockTyped.Deployed
