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
variable {I : Inputs} {X : Type}

/-- A prover sends its ticket before learning which entries to open. -/
inductive PoUWReply | ticket | opening

open Verity Verity.Dataflow

/-- The declaration and two disjoint bundles of verifier wires. Each issue
    reads its own bundle after the declaration or ticket. With a provider
    the bundles are empty and the same ordering dependencies remain. -/
def ticketAndOpening {k : Nat}
    (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) :
    Dataflow (Placed Party (Instruction (Move I p v PoUWReply) WireFn)) (Fin (k+1)) (Fin 5) :=
  let issue (q : I v Message × Nat) : Interaction I p v (Fin (k/2+1)) Unit PoUWReply :=
    .atom (.action (.challenge q))
  let ticket : Interaction I p v (Fin 1) Unit PoUWReply :=
    .atom (.action (.reply .ticket witness fun x args => form x (args 0)))
  let open_ : Interaction I p v (Fin 2) Unit PoUWReply :=
    .atom (.action (.reply .opening witness fun x args => opening x (args 0) (args 1)))
  .letOp ⟨v,issue salt,inferInstance⟩ (Fin.cases 0 fun i => ⟨i.val + 1, by omega⟩) <|
  .letOp ⟨p,ticket.withInput,inferInstance⟩ (fun _ => .inr ()) <|
  .letOp ⟨v,(issue sample).withInput,inferInstance⟩
    (Fin.cases (.inr (.inr ())) (fun i => .inl (.inl ⟨k/2 + i.val + 1, by omega⟩))) <|
  .letOp ⟨p,open_,inferInstance⟩
    #v[.inl (.inr (.inl 0)), .inr (.inr ())].get <|
  .ret #v[.inl (.inl (.inl (.inl 0))), .inl (.inl (.inl (.inr ()))),
    .inl (.inr (.inl 0)), .inl (.inr (.inr ())), .inr ()].get

def pouw (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol I 1 :=
  let g := ticketAndOpening (k := 0) p v witness salt sample form opening
  Interaction.live (g.expand Placed.body) check

end Rounds
