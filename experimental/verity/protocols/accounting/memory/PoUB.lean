module

public import verity.protocols.Composition

@[expose] public section

namespace Rounds
variable {I : Inputs} {X : Type} {Y Z : Type}

/-- Fix the store at input zero before issuing the seed. The receipt
    precedes the position challenge. -/
def poub (p a v : Party) (witness : I p X) (seed : I a Message × Nat)
    (sample : I a Y) (measurement : I a Z)
    (receipt : X → Message → Option Message)
    (position : Y → Message → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (pass : Z → List Message → Bool) : Protocol (Local I) (Fin 1) Unit :=
  .step (.issue a seed) #v[0] <|
  .step (.read p witness receipt) #v[1] <|
  .step (.read₂ a sample position) #v[1,2] <|
  .step (.read₂ p witness opening) #v[1,3] <|
  .step (.atParty a (.ask measurement) (fun x xs => some [pass x xs])) #v[0,1,2,3,4] <|
  .step (.all v) #v[5] (.ret fun _ => 6)

end Rounds
