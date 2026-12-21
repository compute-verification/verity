import verity.protocols.Composition
import verity.circuits.Query

namespace Exchange
open Verity (Bits Message)

variable {I : Inputs} {n : Nat}

/-- A single opening against the parent's statement. Salt and roots can
    be shared by any number of products. -/
def pouw (makeOpening : Expr (I prover → Message n))
    (verifyOpening : Expr (Bits n → I verifier → Bool)) : Script I Unit := do
  let opening ← publish makeOpening
  check (verifyOpening <*> opening)

end Exchange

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
