import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

/-- Publish the declaration once. The supplied check compares it with the
    verifier's setup input, including any registered information and policy.
    Establishing that setup is external to this period. -/
def declaration {I : Inputs} {w : Nat}
    (declare : I prover → Message w)
    (verifyDeclaration : Bits w → I verifier → Bool) : Script I (Expr (Bits w)) := do
  let declared ← publish (pure declare)
  check (verifyDeclaration <$> declared)
  return declared

end Exchange
