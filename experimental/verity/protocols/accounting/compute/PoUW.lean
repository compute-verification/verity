module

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

def pouwMessages (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message) :
    Interaction I p v (Fin 1) (Fin 5) PoUWReply :=
  .step (.challenge salt) #v[0] <|
  .step (.reply .ticket witness fun x args => form x (args 0)) #v[1] <|
  .step (.challenge sample) #v[2] <|
  .step (.reply .opening witness fun x args => opening x (args 0) (args 1)) #v[1,3] <|
  .ret id

def pouw (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol I 1 :=
  Interaction.live (pouwMessages p v witness salt sample form opening) check

end Rounds
