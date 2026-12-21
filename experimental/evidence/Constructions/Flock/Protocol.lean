import verity.protocols.Composition

namespace Exchange
open Verity (Bits)
variable {I : Inputs} {S : Type} {n : Nat}

/-- One locally checked statement for both terminal proof frames. -/
def verifyFlock (verify : S → Bits n → Bits n → Bool)
    (request : Option S) (firstFrame secondFrame : Bits n) : Bool :=
  request.any fun s => verify s firstFrame secondFrame

/-- Flock's two terminal proof frames. The verifier checks both against
    the same sampled statement and the record of the inner exchange. -/
def flock (frame : Fin 2 → I prover → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S)) : Script I Unit := do
  let firstFrame ← message? prover [verifier] (pure (frame 0))
  let secondFrame ← message? prover [verifier] (pure (frame 1))
  check ((fun s a b _ => verifyFlock verify s a b) <$> request <*> firstFrame <*> secondFrame)

end Exchange
