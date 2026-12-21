import verity.protocols.Declaration

namespace Exchange
open Verity (Bits Message)

/-- Publish and check one declaration. Give the same message to the proof
    and each accounting protocol. A protocol can ignore it or route the
    information a party needs through an explicit message. -/
def period {I : Inputs} {n : Nat}
    (declare : I prover → Message n)
    (verifyDeclaration : Bits n → I verifier → Bool)
    (proof : Expr (Bits n) → Script I Unit)
    (accounting : List (Expr (Bits n) → Script I Unit)) : Script I Unit := do
  let declared ← declaration declare verifyDeclaration
  (proof :: accounting).foldr (fun protocol rest => parallel (protocol declared) rest) (pure ())

end Exchange
