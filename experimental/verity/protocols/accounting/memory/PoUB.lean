import verity.protocols.accounting.Attestation

namespace Rounds
variable {I : Inputs} {X : Type} {Y Z : Type}

def poub (p a v : Party) (witness : I p X) (seed : I a Message)
    (sample : I a Y) (measurement : I a Z)
    (receipt : X → Message → Option Message)
    (position : Y → Message → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (pass : Z → List Message → Bool) : Protocol I :=
  [challenge a [] seed,
   ⟨p, [0], .ask witness, fun x xs => xs.head?.bind (receipt x), false⟩,
   ⟨a, [0,1], .ask sample, fun t xs => match xs with
      | [s,r] => position t s r
      | _ => none, false⟩,
   ⟨p, [0,2], .ask witness, fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   ⟨a, [0,1,2,3], .ask measurement, fun x xs => some [pass x xs], false⟩,
   report v 4]

end Rounds
