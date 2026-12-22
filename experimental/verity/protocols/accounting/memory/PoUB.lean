import verity.protocols.Composition
import verity.protocols.Dataflow

namespace Rounds
variable {I : Inputs} {X : Type} {Y Z : Type}

/-- Fix the store at input zero before issuing the seed. The receipt
    precedes the position challenge. -/
def poub (p a v : Party) (witness : I p X) (seed : I a Message × Nat)
    (sample : I a Y) (measurement : I a Z)
    (receipt : X → Message → Option Message)
    (position : Y → Message → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (pass : Z → List Message → Bool) : Protocol I :=
  [challenge a [0] seed,
   reply p witness 1 receipt,
   reply₂ a sample 1 2 position,
   reply₂ p witness 1 3 opening,
   ⟨a, [0,1,2,3,4], .ask measurement, fun x xs => some [pass x xs], false⟩,
   Protocol.allOf v [5]]

end Rounds
