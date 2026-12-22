import verity.protocols.accounting.Attestation

namespace Rounds
variable {I : Inputs} {X : Type} {Y : Type}

def pous (p a v : Party) (count : Nat) (witness : I p X)
    (address : Fin count → I a Message) (measurement : Fin count → I a Y)
    (read : X → Message → Option Message)
    (timely : Fin count → Y → Message → Message → Bool) : Protocol I :=
  let probe := fun i : Fin count =>
    let j := 3*i.val
    [challenge a [] (address i),
     ⟨p, [j], .ask witness, fun x xs => xs.head?.bind (read x), false⟩,
     ⟨a, [j,j+1], .ask (measurement i), fun x xs => match xs with
        | [q,b] => some [timely i x q b]
        | _ => none, false⟩]
  (List.finRange count).flatMap probe ++
    [⟨a, (List.range count).map (fun i => 3*i+2), .none,
       fun _ xs => some [count > 0 && xs.all (· == [true])], false⟩,
     report v (3*count)]

end Rounds
