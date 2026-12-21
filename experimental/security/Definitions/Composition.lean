import security.Definitions.Goals
import security.Definitions.Finite

namespace Verity.Security

/-- All checks concern the same actual computation and the same explanation.
    A different declaration per check would give a different guarantee.
    Every error counts the joint event in the original trial list. -/
def Composition {Run C D I : Type} (runs : List Run) (one : Run → Prop)
    (actual : Run → C) (explain : Run → D) (checks : List I)
    (claim : I → C → D → Prop) (error : I → Nat) (hardware prohibited : C → Prop) : Prop :=
  (∀ w, hardware (actual w)) →
  (∀ i ∈ checks, hits runs (fun w => one w ∧ ¬claim i (actual w) (explain w)) ≤ error i) →
  (∀ c, hardware c → enforced (fun x e => ∀ i ∈ checks, claim i x e) c → ¬prohibited c) →
  Sound one actual prohibited (fun event => hits runs event ≤ (checks.map error).sum)

end Verity.Security
