import security.Definitions.Complexity
import security.Definitions.Finite

namespace Verity.Security
/-- A single assignment opens the boundary of every sampled block and
    satisfies every sampled equation. The sampler may repeat a block. -/
def Sampled {I B T : Type} (ids : I → B) (opens correct : B → T → Prop) : Prop :=
  ∃ τ, ∀ i, opens (ids i) τ ∧ correct (ids i) τ

/-- M is the set of incorrect blocks on the common declared assignment.
    A fresh challenge may affect subsequent messages. The missed set is
    charged against all trials, including aborts. -/
def Sampling {H R B : Type} (histories : List H) (coins : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (miss : H × R → (B → Prop) → Prop) (k : Nat) : Prop :=
  (Prod.fst ⟶[∞,0] M) →
  (∀ w, one w → miss w (M w)) →
  (∀ h bad, (∃ b, bad b) → hits coins (fun r => miss (h,r) bad) ≤ k) →
  hits (histories.flatMap fun h => coins.map (Prod.mk h))
    (fun w => one w ∧ ∃ b, M w b) ≤ histories.length * k

/-- The child argument must establish the exact statement selected by
    its parent. A missing request cannot justify a positive verdict.
    The experiment separately bounds the trials on which this fails. -/
def Proves {S : Type} (request : Option S) (claim : S → Prop) (one : Prop) : Prop :=
  one → ∃ s, request = some s ∧ claim s

end Verity.Security
