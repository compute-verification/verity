import verity.protocols.Round
import verity.circuits.Query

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

def pouw (p v : Party) (witness : I p X) (salt sample : I v Message × Nat)
    (form : X → Message → Option Message)
    (opening : X → Message → Message → Option Message)
    (check : List Message → Bool) : Protocol I :=
  [challenge v [0] salt,
   ⟨p, [1], .ask witness, fun x xs => xs.head?.bind (form x), false⟩,
   challenge v [2] sample,
   ⟨p, [1,3], .ask witness, fun x xs => match xs with
      | [s,i] => opening x s i
      | _ => none, false⟩,
   verdict v [0,1,2,3,4] check]

end Rounds
