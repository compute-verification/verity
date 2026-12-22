import verity.protocols.Composition

namespace Rounds
variable {I : Inputs}

/-- Publish once. Policy, the argument and the accounting checks each
    receive just that declaration. Only the verifier joins their results. -/
def period (v : Party) (declaration : Graph I 0) (policy : Message → Bool)
    (proof : Graph I 1) (accounting : List (Graph I 1)) : Except String (Graph I 0) := do
  let permitted : Graph I 1 :=
    .step (.test v fun xs => xs.head?.any policy) #v[0] (.ret fun _ => 1)
  let checks ← allChecks v (permitted :: proof :: accounting)
  return declaration.plug (checks.rewire fun _ => .inr ())

end Rounds
