module

public import verity.protocols.accounting.compute.Batch

@[expose] public section
set_option autoImplicit false
namespace Verity.Compute

/-- Every prerequisite must hold throughout the family used for the match. -/
def Batch.supportedOn {W Pos Block : Type} (b : Batch Pos Block) (E : W → Prop)
    (good : W → Block → Prop) (i : Pos) :=
  i ∈ b.positions ∧ ∀ j ∈ b.needs i, ∀ w, E w → good w j

end Verity.Compute
