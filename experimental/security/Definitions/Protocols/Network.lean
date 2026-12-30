module

public import security.Definitions.Models.Hardware

@[expose] public section

set_option autoImplicit false

namespace Verity
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}

/-- The positive-capacity routes entering these devices consist solely of a → b.
    This is a condition on hardware topology, independent of any run or message. -/
def Mediated (X : L → Prop) (rate : L → L → Nat) (a b : L) : Prop :=
  ¬ X a ∧ X b ∧ ∀ u v, ¬ X u → X v → 0 < rate u v → u = a ∧ v = b

namespace Pebbling
variable (q : Pebbling p) (devices : L → Prop) {space : L → Nat} {rate : L → L → Nat}

/-- On one directed link at one tick, the labels select declared values
    in order, with repetition. The construction supplies their encoding
    (for example an existing commitment). An empty list requires silence. -/
def carries {G : Type} (τ : C.Trace) (a b : L) (t : Nat)
    (labels : List G) (encode : G → List Bool) : Prop :=
  (q.link a b t).map (fun d => τ d.gate) = labels.flatMap encode

end Pebbling
end Verity
