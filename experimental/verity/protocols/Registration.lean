import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

/-- Publish the declaration once. The supplied check compares it with the
    verifier's setup input, including any registered information and policy.
    Establishing that setup is external to this period. -/
def declaration {I : Inputs} {w : Nat}
    (declare : I prover → Message w)
    (valid : Bits w → I verifier → Bool) : Script I (Expr (Bits w)) := do
  let d ← publish (pure declare)
  check (valid <$> d)
  return d

end Exchange
