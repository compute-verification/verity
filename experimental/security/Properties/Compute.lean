import verity.protocols.accounting.compute.Compute
import security.Definitions.Finite
import security.Definitions.Protocols.PoUW

set_option autoImplicit false
namespace Verity.Compute
variable {Pos Block : Type}

/-- Equiprobable pairs for the two SPOT challenges. The first selects
a position and all its prerequisites, the second a common child index. -/
def Batch.samples (b : Batch Pos Block) : List (Pos × Fin b.children) :=
  b.positions.flatMap fun i => (List.finRange b.children).map (Prod.mk i)

/-- For any fixed set M of incorrect stage-one blocks, either enough
positions survive, or at most maxUndetected pairs avoid every selected
incorrect child. Its index can depend on the first challenge only. -/
def Sufficient (b : Batch Pos Block) (t : Target) : Prop :=
  sufficient b.positions.length b.children t = true →
  ∀ M : Block → Bool, (PoUW.credited b.positions b.needs M).length + t.residual < t.budget →
  ∀ pick : Pos → Block → Fin b.children,
    hits b.samples (fun w => ∀ j ∈ b.needs w.1, M j = true → pick w.1 j ≠ w.2) ≤ t.maxUndetected

end Verity.Compute
