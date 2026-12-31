module

public import verity.Projection
public import verity.protocols.Composition

@[expose] public section

namespace Rounds
variable {I : Inputs} {X : Type}

/-- A prover sends its ticket before learning which entries to open. -/
inductive TicketReply | ticket | opening

open Verity Verity.Dataflow

/-- The declaration and two disjoint bundles of verifier wires. Each issue
    reads its own bundle after the declaration or ticket. With a provider
    the bundles are empty and the same ordering dependencies remain. -/
def ticketAndOpening {k : Nat}
    (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) :
    Program (Instruction (Send I p v TicketReply) WireFn) Party (Fin (k+1)) (Fin 5) :=
  let issue (q : I v Message × Nat) : Send I p v TicketReply (k/2+1) :=
    .verifier q
  let ticket : Send I p v TicketReply 1 :=
    .prover .ticket witness fun x args => form x (args 0)
  let reveal : Send I p v TicketReply 2 :=
    .prover .opening witness fun x args => opening x (args 0) (args 1)
  .let (issue salt).placed (Fin.cases 0 fun i => ⟨i.val + 1, by omega⟩) <|
  .let (ticket.placedWithInput) (fun _ => .inr ()) <|
  .let ((issue sample).placedWithInput)
    (Fin.cases (.inr (.inr ())) (fun i => .inl (.inl ⟨k/2 + i.val + 1, by omega⟩))) <|
  .let reveal.placed
    #v[.inl (.inr (.inl 0)), .inr (.inr ())].get <|
  .ret #v[.inl (.inl (.inl (.inl 0))), .inl (.inl (.inl (.inr ()))),
    .inl (.inr (.inl 0)), .inl (.inr (.inr ())), .inr ()].get

def liveTicketAndOpening (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol (Local I) (Fin 1) Unit :=
  let g := ticketAndOpening (k := 0) p v witness salt sample form opening
  Protocol.live (g.filterMapAnnotations fun _ => none) check

end Rounds
