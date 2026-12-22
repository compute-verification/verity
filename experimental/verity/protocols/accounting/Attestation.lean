import verity.protocols.Round

namespace Rounds
variable {I : Inputs} {X : Type}

def network (attester v : Party) (input : I attester X) (observe : X → Message)
    (check : Message → Message → Bool) : Protocol I :=
  [⟨attester, [], .ask input, fun x _ => some (observe x), false⟩,
   verdict v [0,1] fun xs => match xs with
      | [d,r] => check d r
      | _ => false]

def report (v : Party) (i : Nat) : Round I :=
  verdict v [i] fun xs => xs == [[true]]

end Rounds
