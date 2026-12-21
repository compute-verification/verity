import verity.protocols.accounting.Attestation

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat}

/-- Only the network attester supplies the report. The parent binds the
    report check to the declaration and the verifier's local input. -/
def networkReport (report : Expr (I network → Message n))
    (verify : Expr (Bits n → I verifier → Bool)) : Script I Unit :=
  attestation network report verify

end Exchange
