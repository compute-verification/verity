module

public import verity.protocols.Composition

@[expose] public section

namespace Rounds
variable {I : Inputs}

def policyCheck (v : Party) (policy : Message → Bool) : Protocol (Local I) (Fin 1) Unit :=
  .letOp (.action (n := 1) (.test v fun xs => xs.head?.any policy)) (fun _ => 0) (.ret Sum.inr)

/-- Publish once. Policy, the argument and the accounting checks each
    receive just that declaration. Only the verifier joins their results. -/
def period (v : Party) (declaration : Protocol (Local I) (Fin 0) Unit) (policy : Message → Bool)
    (proof : Protocol (Local I) (Fin 1) Unit) (accounting : List (Protocol (Local I) (Fin 1) Unit)) : Except String (Protocol (Local I) (Fin 0) Unit) := do
  let checks ← allChecks v (policyCheck v policy :: proof :: accounting)
  return (checks.rewire fun _ => ()).comp declaration

end Rounds
