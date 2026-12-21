import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat}

/-- Only the network attester supplies the report. The parent binds the
    report check to the declaration and the verifier's local input. -/
def networkReport (makeReport : Expr (I networkAttester → Message n))
    (verifyReport : Expr (Bits n → I verifier → Bool)) : Script I Unit :=
  attestation networkAttester makeReport verifyReport

end Exchange
