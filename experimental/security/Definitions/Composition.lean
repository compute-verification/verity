import security.Definitions.Goals
import security.Definitions.Finite

namespace Verity.Security

/-- Fix a public target. Every feasible computation compatible with the
    declaration must meet it, for every choice of the private evidence. -/
def SufficientFor {C E D : Type} (feasible target : C → Prop)
    (publish : E → D) (claims : C → E → Prop) (d : D) : Prop :=
  ∀ c e, feasible c → publish e = d → claims c e → target c

/-- The child argument must establish the exact statement selected by
    its parent. A missing request cannot justify a positive verdict.
    The experiment separately bounds the runs on which this fails. -/
def Proves {S : Type} (request : Option S) (claim : S → Prop) (one : Prop) : Prop :=
  one → ∃ s, request = some s ∧ claim s

/-- All checks concern the same actual computation and the same explanation.
    A different declaration per check would give a different guarantee.
    Every error counts the joint event in the original list of runs. -/
def Composition {Run C D I : Type} (runs : List Run) (one : Run → Prop)
    (actual : Run → C) (explain : Run → D) (checks : List I)
    (claim : I → C → D → Prop) (error : I → Nat) (hardware prohibited : C → Prop) : Prop :=
  (∀ w, hardware (actual w)) →
  (∀ i ∈ checks, hits runs (fun w => one w ∧ ¬claim i (actual w) (explain w)) ≤ error i) →
  (∀ c, hardware c → enforced (fun x e => ∀ i ∈ checks, claim i x e) c → ¬prohibited c) →
  Sound one actual prohibited (fun event => hits runs event ≤ (checks.map error).sum)

end Verity.Security
