import verity.protocols.Composition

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
   ⟨p, [1], .ask witness, fun x xs => xs.head?.bind (receipt x), false⟩,
   ⟨a, [1,2], .ask sample, fun t xs => match xs with
      | [s,r] => position t s r
      | _ => none, false⟩,
   ⟨p, [1,3], .ask witness, fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   ⟨a, [0,1,2,3,4], .ask measurement, fun x xs => some [pass x xs], false⟩,
   Protocol.allOf v [5]]

end Rounds
