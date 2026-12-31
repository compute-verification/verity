module

public import Proofs.Constructions.FlockTyped.Verify

/-! **`verifyBytes` with the name of the first test that refuses** (`verifyReport`): the same tests in the same order, so
it returns exactly where `verifyBytes` accepts (`verifyReport_isOk`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness.Refine
open _root_.Flock (F128 Stmt StreamRec Proof Schedule V)

/-- A test by name: a refusal says which it was. -/
def require (name : String) (passes : Bool) : V Unit :=
  if passes then pure () else throw s!"refused by the test {name}"

theorem require_isOk (name : String) (passes : Bool) : (require name passes).isOk = passes := by
  cases passes <;> rfl

theorem andThen_isOk (x y : V Unit) : (x >>= fun _ => y).isOk = (x.isOk && y.isOk) := by
  cases x <;> rfl

/-- `repetitionPasses`, test by test. -/
def repetitionReport (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray) (p : Proof) (r : ℕ)
    (s : StreamRec) : V Unit := do
  require s!"paramsPinned of repetition {r}" (paramsPinned st sch p)
  require s!"shaped of repetition {r}" (shaped S p cap)
  require s!"counted of repetition {r}" (counted st S (coinsOf s))
  require s!"framed of repetition {r}" (framed st sch S p r s)
  require s!"repeats of repetition {r}" (repeats S p (coinsOf s))

theorem repetitionReport_isOk (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray) (p : Proof) (r : ℕ)
    (s : StreamRec) : (repetitionReport st sch S cap p r s).isOk = repetitionPasses st sch S cap p r s := by
  simp only [repetitionReport, repetitionPasses, andThen_isOk, require_isOk, Bool.and_assoc]

/-- `verifyBytes`, test by test. -/
def verifyReport (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray)
    (parts : CheckParts F128 (constraintsOf st h wf) := plainParts lagrange packing _) : V Unit :=
  let S := constraintsOf st h wf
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
    require "typedAccepts" (typedAccepts S d parts)

/-- **The report returns exactly where `verifyBytes` accepts.** -/
theorem verifyReport_isOk (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) :
    (verifyReport st h wf text proofs).isOk = verifyBytes st h wf text proofs := by
  unfold verifyReport verifyBytes
  cases decode st text proofs with
  | none => rfl
  | some d => simp only [fileChecks, andThen_isOk, require_isOk, repetitionReport_isOk, Bool.and_assoc]

end Constructions.FlockTyped.Deployed
