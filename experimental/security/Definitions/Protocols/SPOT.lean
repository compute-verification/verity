import security.Definitions.Complexity
import security.Definitions.Finite

namespace Verity.Security

/-- The partial assignment fixes every boundary value. Any additional
    values it fixes, including interior ones, must also be respected. -/
def OpensBlock {Op : Nat → Type} (D : CircuitDescription Op) (fixed : D.PartialTrace)
    (inside : D.Gate → Prop) (τ : D.Trace) : Prop :=
  D.agrees fixed τ ∧ ∀ g, D.boundary inside g → fixed g = some (τ g)

/-- M for one stage. A block is incorrect if no completion satisfies
    its gate equations with the required boundary values. -/
def incorrectBlocks {Op : Nat → Type} {B : Type} (D : CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (fixed : D.PartialTrace)
    (block : B → D.Gate → Prop) (b : B) : Prop :=
  ¬ ∃ τ, OpensBlock D fixed (block b) τ ∧ ∀ g, block b g → D.correctAt eval τ g

/-- A single assignment opens the boundary of every sampled block and
    satisfies every sampled equation. The sampler may repeat a block. -/
def Sampled {I B T : Type} (ids : I → B) (opens correct : B → T → Prop) : Prop :=
  ∃ τ, ∀ i, opens (ids i) τ ∧ correct (ids i) τ

/-- One stage. The history fixes M before the challenge selects blocks.
    Count all continuations, including aborts. -/
def Sampling {H R B I : Type} (histories : List H) (coins : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (sample : H × R → I → B) (k : Nat) : Prop :=
  (Prod.fst ⟶[∞,0] M) →
  (∀ w, one w → ∀ i, ¬M w (sample w i)) →
  (∀ h (bad : B → Prop), (∃ b, bad b) →
    hits coins (fun r => ∀ i, ¬bad (sample (h,r) i)) ≤ k) →
  hits (histories.flatMap fun h => coins.map (Prod.mk h))
    (fun w => one w ∧ ∃ b, M w b) ≤ histories.length * k

/-- The child argument must establish the exact statement selected by
    its parent. A missing request cannot justify a positive verdict.
    The experiment separately bounds the trials on which this fails. -/
def Proves {S : Type} (request : Option S) (claim : S → Prop) (one : Prop) : Prop :=
  one → ∃ s, request = some s ∧ claim s

end Verity.Security
