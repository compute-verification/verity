import verity.Exchange.Protocols
import verity.Exchange.Runtime
import security.Definitions.Protocols.SPOT

namespace Verity.Properties
open Exchange

/-- The request that SPOT passes to its child uses the two challenges
    and the commitment in between, all from the same transcript. -/
def SPOT {I : Exchange.Inputs} {S : Type} {a n b : Nat}
    (commit : Expr (Bits a → I prover → Message n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Protocol I verifier) : Prop :=
  let (request,p) := (spot a b commit derive).run prior
  p.rounds = prior.rounds + 3 ∧
  p.messages.size = prior.messages.size + 3 ∧
  request.needs = derive.needs ++
    [⟨prior.messages.size,a⟩, ⟨prior.messages.size+1,n⟩, ⟨prior.messages.size+2,b⟩] ∧
  ∀ h, request.run h = do
    let f ← derive.run h
    let group ← lookup h ⟨prior.messages.size,a⟩
    let root ← lookup h ⟨prior.messages.size+1,n⟩
    let member ← lookup h ⟨prior.messages.size+2,b⟩
    return f group root member

end Verity.Properties
