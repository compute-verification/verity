import verity.protocols.proof.Sampling
import security.Definitions.Complexity
import security.Definitions.Finite

namespace Verity.Security

/-- Local correctness of one subcircuit. Only its inputs and outputs
    are read from io. Missing bits fail. Other claims are irrelevant. -/
def LocallyCorrect {Op : Nat → Type} (D : CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool)
    (io : D.PartialTrace) (inside : D.Gate → Prop) : Prop :=
  ∃ t, (∀ g, D.boundary inside g → io g = some (t g)) ∧
       ∀ g, inside g → D.correctAt eval t g

/-- The incorrect blocks at one stage, before its challenge. -/
def incorrect {Op : Nat → Type} {B : Type} (D : CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (io : D.PartialTrace)
    (block : B → D.Gate → Prop) (b : B) : Prop :=
  ¬ LocallyCorrect D eval io (block b)

/-- A single assignment agrees with each sampled input and output and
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

variable {A R B : Type}

/-- The child statements selected by the actual challenge pair.
    One intermediate reply fixes their interpretation for this parent sample. -/
def Selected {Y : Type} (s : SPOT.SamplingDesign A R B)
    (correct : A → Y → (b : B) → Fin (s.children b) → Prop)
    (w : A × R) (y : Y) : Prop :=
  ∀ b ∈ s.stageOne w.1, ∀ k ∈ s.stageTwo w.1 w.2 b, correct w.1 y b k

/-- The consumer specifies which sets M of incorrect parents are harmful.
    A refinement can depend on the first challenge a. Every selected
    incorrect parent must have an incorrect child fixed before r. -/
def Coverage (s : SPOT.SamplingDesign A R B) (harmful : (B → Bool) → Prop)
    (ε : ErrorRate) : Prop :=
  ε.valid = true ∧ 0 < s.pairs.length ∧
  ∀ M, harmful M →
  ∀ bad : A → (b : B) → Fin (s.children b) → Prop,
    (∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k) →
    hits s.pairs (fun w => ∀ b ∈ s.stageOne w.1,
      ∀ k ∈ s.stageTwo w.1 w.2 b, ¬bad w.1 b k) ≤ ε.allowance s.pairs.length

end Verity.Security
