import verity.protocols.Composition

namespace Rounds
variable {I : Inputs} {X : Type} {Y : Type}

/-- Input zero fixes the store for all probes. Only the attester reads it. -/
def pous (p a v : Party) (count : Nat) (witness : I p X)
    (address : Fin count → I a Message × Nat) (measurement : Fin count → I a Y)
    (read : X → Message → Option Message)
    (timely : Fin count → Y → List Message → Bool) : Protocol I :=
  let probe := fun i : Fin count =>
    let j := 1+3*i.val
    [challenge a [0] (address i),
     ⟨p, [j], .ask witness, fun x xs => xs.head?.bind (read x), false⟩,
     ⟨a, [0,j,j+1], .ask (measurement i), fun x xs => some [timely i x xs], false⟩]
  (List.finRange count).flatMap probe ++
    [{Protocol.allOf a ((List.range count).map (fun i => 3*i+3)) with output := false},
     Protocol.allOf v [3*count+1]]

end Rounds
