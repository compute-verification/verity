import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat}

/-- The attester sends a report. The verifier checks it at the period boundary. -/
def attestation (attester : Party) (makeReport : Expr (I attester → Message n))
    (verifyReport : Expr (Bits n → I verifier → Bool)) : Script I Unit := do
  let report ← message attester [verifier] makeReport
  check (verifyReport <*> report)

/-- For each memory protocol the attester reports one bit to the verifier. -/
def memoryReport (passed : Expr (I memoryAttester → Bool)) : Script I Unit :=
  attestation memoryAttester
    ((fun f x => Thunk.pure (fun _ => f x)) <$> passed : Expr (I memoryAttester → Message 1))
    (pure fun report _ => report 0)

end Exchange
