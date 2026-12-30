module

public import security.Definitions.Goals
public import security.Definitions.Finite

@[expose] public section

namespace Verity.Security

/-- d is the declaration message, which may be a commitment.
    A claim about private data must say how it is tied to d. -/
def SufficientFor {C D : Type} (feasible target : C → Prop)
    (claims : C → D → Prop) (d : D) : Prop :=
  ∀ c, feasible c → claims c d → target c

/-- The child argument must establish the exact statement selected by
    its parent. A missing request cannot justify a positive verdict.
    The experiment separately bounds the runs on which this fails. -/
def Proves {S : Type} (request : Option S) (claim : S → Prop) (one : Prop) : Prop :=
  one → ∃ s, request = some s ∧ claim s

/-- one i w c d means that check i returned 1 in run w with actual
    computation c and declaration message d. Count a false claim even if
    a sibling aborts. Combine verdicts only for the same w, c and d. -/
def Composition {Run C D I : Type} (runs : List Run) (checks : List I)
    (one : I → Run → C → D → Prop) (claim : I → C → D → Prop) (error : I → Nat)
    (allowed : D → Prop) (feasible target : C → Prop) : Prop :=
  (∀ d, allowed d → SufficientFor feasible target (fun c msg => ∀ i ∈ checks, claim i c msg) d) →
  (∀ i ∈ checks, hits runs (fun w => ∃ c d, one i w c d ∧ ¬claim i c d) ≤ error i) →
  hits runs (fun w => ∃ c d, feasible c ∧ allowed d ∧
    (∀ i ∈ checks, one i w c d) ∧ ¬target c) ≤ (checks.map error).sum

end Verity.Security
