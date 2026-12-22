import evidence.legacy.Composition

namespace Exchange
open Verity (Packed)

/-- Only the result of the attester's local checks goes to the verifier. -/
def memoryReport {I : Inputs} {v : Party} (attester : Party)
    (passed : Expr (I attester → Bool)) : Build I v Unit :=
  discard <| checkedMessage attester
    ((fun f x => Thunk.pure (fun _ => f x)) <$> passed : Expr (I attester → Packed 1))
    (pure fun report _ => report 0)

end Exchange
