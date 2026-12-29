module

public import security.Definitions.Correspondence
public import verity.circuits.Description

/-! Two independent claims. A binding message need not have been
    computed on the prover's devices. Observing a computation says
    nothing about the uniqueness of an opening. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Commitment

/-- Fix the statement and slot in opens. Use on the runs where binding
    holds, charging the exceptional event separately. -/
def Binding {M X : Type} (opens : M → X → Prop) :=
  ∀ m u v, opens m u → opens m v → u = v

/-- The designated input positions enter an actual block. Its designated
    outputs carry the observed receipt for those inputs. Include randomness
    in the input if needed. No claim of work, exclusivity or provenance
    outside these positions follows from these equations alone. -/
def Produced {Op : Nat → Type} {I O : Type} (C : CircuitDescription Op)
    (S : C.Gate → Prop) (src : I → Option C.Gate) (out : O → C.Gate)
    (commit : (I → Bool) → O → Bool) (τ : C.Trace) (x : I → Bool) (receipt : O → Bool) :=
  (∀ i g, src i = some g → C.enters S g) ∧ Materialized τ x src ∧
  (∀ j, S (out j) ∧ τ (out j) = receipt j) ∧ receipt = commit x

end Verity.Commitment
