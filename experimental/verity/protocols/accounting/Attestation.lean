import verity.protocols.Composition

namespace Rounds
variable {I : Inputs} {X : Type}

def network {S : Type} (attester v : Party) (input : I attester X) (observe : X → Message)
    (select : Message → Option S) (check : S → Message → Bool) : Protocol I :=
  [⟨attester, [], .ask input, fun x _ => some (observe x), false⟩,
   verdict v [0,1] (onStatement select fun s xs => match xs with
      | [r] => check s r
      | _ => false)]

end Rounds
