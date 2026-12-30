module

public import verity.protocols.Composition

@[expose] public section

namespace Rounds
variable {I : Inputs} {X : Type}

def network {S : Type} (attester v : Party) (input : I attester X) (observe : X → Message)
    (select : Message → Option S) (check : S → Message → Bool) : Protocol (Local I) (Fin 1) Unit :=
  .step (.source attester input observe) #v[] <|
  .step (.test v (onStatement select fun s xs => match xs with
      | [r] => check s r
      | _ => false)) #v[0,1] (.ret fun _ => 2)

/-- Space and bandwidth see the attester's store. Only the verifier
    compares it with the declaration. -/
def memoryAccounting (a v : Party) (input : I a X) (store : X → Message)
    (space bandwidth : Protocol (Local I) (Fin 1) Unit) (same : List Message → Bool) : Except String (Protocol (Local I) (Fin 1) Unit) := do
  let probes ← parallelChecks v [space,bandwidth]
  let tests : Protocol (Local I) (Fin 2) (Fin 2) := probes.rewire fun _ => 1
  return .step (.source a input store) #v[] <|
    tests.append <|
    .step (.test v same) #v[0,1] <|
    .step (.all v) #v[2,3,4] (.ret fun _ => 5)

end Rounds
