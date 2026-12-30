module

public import verity.protocols.Composition

@[expose] public section

namespace Rounds
open Verity
variable {I : Inputs} {X : Type} {Y : Type}

/-- Input zero fixes the store for all probes. Only the attester reads it. -/
def pous (p a v : Party) (count : Nat) (witness : I p X)
    (address : Fin count → I a Message × Nat) (measurement : Fin count → I a Y)
    (read : X → Message → Option Message)
    (timely : Fin count → Y → List Message → Bool) : Protocol (Local I) (Fin 1) Unit :=
  let probe : Fin count → Protocol (Local I) (Fin 1) Unit := fun i =>
    .step (.issue a (address i)) #v[0] <|
    .step (.read p witness read) #v[1] <|
    .step (.atParty a (.ask (measurement i)) (fun x xs => some [timely i x xs])) #v[0,1,2]
      (.ret fun _ => 3)
  Verity.Dataflow.Program.comp (.letOp (.action (.all a)) (fun i : Fin count => .inr (i,())) <|
    .letOp (.action (.all v)) (fun _ : Fin 1 => .inr ()) (.ret Sum.inr)) ((Dataflow.Program.mapIndexed probe).rewire fun _ => 0).withInput

end Rounds
