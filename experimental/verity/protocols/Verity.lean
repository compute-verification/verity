import verity.protocols.Registration
import verity.protocols.proof.SPOT

namespace Exchange
open Verity (Bits Message)

/-- A period with a shared declaration. Each child supplies its own
    checks. Only the parent connects their inputs and selects the proof. -/
def period {I : Inputs} {S : Type} {w a n b : Nat}
    (declare : I prover → Message w)
    (valid : Bits w → I verifier → Bool)
    (commit : Bits w → Bits a → I prover → Message n)
    (derive : Bits w → Bits a → Bits n → Bits b → Option S)
    (prove : Expr (Option S) → Script I Unit)
    (work link : Expr (Bits w) → Script I Unit)
    (storage : Script I Unit) : Script I Unit := do
  let d ← declaration declare valid
  let audit : Script I Unit := do
    let request ← spot a b (commit <$> d) (derive <$> d)
    prove request
  parallel audit (parallel (work d) (parallel (link d) storage))

end Exchange
