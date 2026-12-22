import verity.protocols.proof.SPOT
import verity.runtime.Runtime
import security.Definitions.Protocols.SPOT

namespace Verity.Properties
open Exchange

/-- The proof request uses the stage-one challenge, the intervening
    commitment and the stage-two challenge from one transcript. -/
def SPOT {I : Exchange.Inputs} {S : Type} {a n b : Nat} {v : Party} (sender : Party)
    (commit : Expr (Bits a → I sender → Message n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Builder I v) : Prop :=
  let (request,p) := (spot sender a b commit derive).run prior
  p.rounds = prior.rounds + 3 ∧
  p.messages.size = prior.messages.size + 3 ∧
  request.needs = derive.needs ++
    [⟨prior.messages.size,a⟩, ⟨prior.messages.size+1,n⟩, ⟨prior.messages.size+2,b⟩] ∧
  ∀ h, request.run h = do
    let f ← derive.run h
    let stageOneChallenge ← lookup h ⟨prior.messages.size,a⟩
    let commitment ← lookup h ⟨prior.messages.size+1,n⟩
    let stageTwoChallenge ← lookup h ⟨prior.messages.size+2,b⟩
    return f stageOneChallenge commitment stageTwoChallenge

end Verity.Properties
