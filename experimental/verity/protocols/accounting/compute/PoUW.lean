module

public import verity.Projection
public import verity.protocols.Composition
public import verity.circuits.Query

@[expose] public section

namespace Verity.PoUW
variable {Op : Nat → Type} (d : CircuitDescription Op)
  (recognise : List Nat → SubcircuitDescription d.Gate → Bool)
  (paths : List (List Nat))

/-- The construction decides which queried subcircuits are eligible.
    Output lists identify nominations in these constructions.
    Distinct nominations alone never justify adding resource credits. -/
def checkNominations : Bool :=
  let outputs := paths.map fun p => do
    let subcircuit ← d.query p
    if !subcircuit.outputs.isEmpty && recognise p subcircuit then some subcircuit.outputs else none
  outputs.all Option.isSome && decide outputs.Nodup

theorem nominated (ok : checkNominations d recognise paths = true) (p : List Nat) (mem : p ∈ paths) :
    ∃ subcircuit, d.query p = some subcircuit ∧ subcircuit.outputs ≠ [] ∧ recognise p subcircuit = true := by
  have h := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).1 _ (List.mem_map_of_mem mem)
  cases e : d.query p with
  | none => simp [e] at h
  | some subcircuit =>
    refine ⟨subcircuit,rfl,?_⟩
    cases o : subcircuit.outputs <;> cases r : recognise p subcircuit <;> simp [e,o,r] at h ⊢

end Verity.PoUW

namespace Rounds
universe u
variable {I : Inputs} {X : Type}

/-- A prover sends its ticket before learning which entries to open. -/
inductive PoUWReply | ticket | opening

open Verity Verity.Dataflow

/-- Both challenges are local to the verifier. Retain the first challenge on
    the prover and the ticket on the verifier so each crosses exactly once. -/
def ticketAndOpening {L D : Type} {Op : Type → Type → Type u} [Numbering D]
    (p v : L) (statement : D)
    (challenge : Dataflow Op D Unit) (ticket : Dataflow Op (Fin 1) Unit)
    (sample : Dataflow Op (D ⊕ Unit) Unit) (opening : Dataflow Op (Fin 2) Unit) :
    Dataflow (Placed L Op) D (Fin 5) :=
  .letOp ⟨v,challenge,inferInstance⟩ id <|
  .letOp ⟨p,ticket.withInput,inferInstance⟩ (fun _ => .inr ()) <|
  .letOp ⟨v,sample.withInput,inferInstance⟩
    (Sum.elim (fun d => .inl (.inl d)) (fun _ => .inr (.inr ()))) <|
  .letOp ⟨p,opening,inferInstance⟩
    #v[.inl (.inr (.inl 0)), .inr (.inr ())].get <|
  .ret #v[.inl (.inl (.inl (.inl statement))), .inl (.inl (.inl (.inr ()))),
    .inl (.inr (.inl (.inr ()))), .inl (.inr (.inr ())), .inr ()].get

/-- Erasing placement supplies the same exchange to normalization. -/
def pouwMessages (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) :
    Interaction I p v (Fin 1) (Fin 5) PoUWReply :=
  (ticketAndOpening (Op := Instruction (Move I p v PoUWReply) WireFn) p v (0 : Fin 1)
    (.atom (.action (.challenge salt)))
    (.atom (.action (.reply .ticket witness fun x args => form x (args 0))))
    ((atom (.action (.challenge (n := 1) sample))).rewire (fun _ => .inr ()))
    (.atom (.action (.reply .opening witness fun x args => opening x (args 0) (args 1))))).expand Placed.body

/-- The recursive compiler consumes exactly the messages of the placed exchange. -/
theorem pouwMessages_eq (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) :
    pouwMessages p v witness salt sample form opening =
      .step (.challenge salt) #v[0] (
      .step (.reply .ticket witness fun x args => form x (args 0)) #v[1] (
      .step (.challenge sample) #v[2] (
      .step (.reply .opening witness fun x args => opening x (args 0) (args 1)) #v[1,3] (
      .ret id)))) := by
  simp only [pouwMessages, ticketAndOpening, step, expand, atom, withInput,
    Internal.splice, rewire, comp, letOp.injEq, heq_eq_eq, true_and, ret.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  all_goals
    funext i
    repeat' first | rfl | exact Fin.elim0 i | (refine Fin.cases ?_ (fun i => ?_) i; · rfl)

def pouw (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol I 1 :=
  Interaction.live (pouwMessages p v witness salt sample form opening) check

end Rounds
