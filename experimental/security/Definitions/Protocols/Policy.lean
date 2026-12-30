module

public import verity.circuits.Description
public import security.Definitions.Protocols.Registration

@[expose] public section

namespace Verity.Security

/-- Each block contains at most c operations and uses at most k distinct
    external sources besides registered primary inputs. A computed value
    from another block is charged even if its value has been registered. -/
def Within {Op : Nat → Type} {n : Nat} (D : CircuitDescription Op)
    (registered : D.Gate → Prop) (blockOf : D.Gate → Fin n) (c k : Nat) : Prop :=
  ∀ j, let inside := fun g => D.computed g = true ∧ blockOf g = j
       ((List.finRange D.size).filter fun g => D.computed g && blockOf g == j).length ≤ c ∧
       ∃ charged : List D.Gate, charged.Nodup ∧ charged.length ≤ k ∧
         ∀ h, inside h → ∀ g ∈ D.sources h,
           inside g ∨ g ∈ charged ∨ (D.computed g = false ∧ registered g)

end Verity.Security
