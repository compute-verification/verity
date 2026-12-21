import verity.protocols.Composition

namespace Exchange
open Verity (Bits)
variable {I : Inputs} {S : Type} {n : Nat}

/-- One locally checked statement for both terminal replies. -/
def verifyFlock (verify : S → Bits n → Bits n → Bool)
    (request : Option S) (x y : Bits n) : Bool :=
  request.any fun s => verify s x y

/-- Flock's two terminal proof frames. The verifier checks both against
    the same sampled statement and the record of the inner exchange. -/
def flock (frame : Fin 2 → I prover → Option (Bits n))
    (verify : S → Bits n → Bits n → Bool) (request : Expr (Option S)) : Script I Unit := do
  let x ← message? prover [verifier] (pure (frame 0))
  let y ← message? prover [verifier] (pure (frame 1))
  check ((fun s a b _ => verifyFlock verify s a b) <$> request <*> x <*> y)

end Exchange
