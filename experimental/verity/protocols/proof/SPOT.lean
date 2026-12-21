import verity.protocols.Composition

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat} {S : Type}

/-- Common two-stage SPOT order. Its caller owns the earlier declaration. -/
def spot (first second : Nat)
    (commit : Expr (Bits first → I prover → Message n))
    (derive : Expr (Bits first → Bits n → Bits second → Option S))
    : Script I (Expr (Option S)) := do
  let group ← random first
  let digest ← publish (commit <*> group)
  let member ← random second
  let request := derive <*> group <*> digest <*> member
  check ((fun x _ => x.isSome) <$> request)
  return request

end Exchange
