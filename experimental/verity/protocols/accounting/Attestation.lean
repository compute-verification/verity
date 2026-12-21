import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat}

def attestation (party : Party) (report : Expr (I party → Message n))
    (verify : Expr (Bits n → I verifier → Bool)) : Script I Unit := do
  let r ← message party [verifier] report
  check (verify <*> r)

/-- Both memory protocols report just the outcome of their local checks. -/
def certifyMemory (ok : Expr (I memory → Bool)) : Script I Unit :=
  attestation memory ((fun f x => Thunk.pure (fun _ => f x)) <$> ok : Expr (I memory → Message 1))
    (pure fun r _ => r 0)

end Exchange
