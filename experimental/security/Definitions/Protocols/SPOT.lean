module

public import verity.protocols.proof.Sampling
public import security.Definitions.Complexity
public import security.Definitions.Finite

@[expose] public section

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

/-- The union of the outputs of the blocks marked in M. A gate counts
    once, including when several other blocks read it. -/
def incorrectOutputs {Op : Nat → Type} {B : Type} (D : CircuitDescription Op)
    (block : B → D.Gate → Prop) (M : B → Bool) (g : D.Gate) : Prop :=
  ∃ b, M b = true ∧ D.exits (block b) g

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

variable {A R B : Type} {n : B → Nat}

/-- Refusal cannot establish a claim. A successful empty sample
    establishes the empty conjunction and counts at full weight. -/
def Selected (s : SPOT.SamplingDesign A R n) (w : A × R)
    (correct : (b : B) → Fin (n b) → Prop) : Prop :=
  match s.stageTwo w.1 w.2 with
  | none => False
  | some xs => ∀ i ∈ xs, correct i.fst i.snd

/-- The probability space belongs to the theorem. These lists count
    all challenges with multiplicity. No executable sampler traverses
    this product. The incorrect children may depend on a but not r. -/
def Coverage (s : SPOT.SamplingDesign A R n) (first : List A) (second : List R)
    (condition : (B → Bool) → Prop) (ε : ErrorRate) : Prop :=
  let pairs := first.flatMap fun a => second.map (Prod.mk a)
  ε.valid = true ∧ 0 < pairs.length ∧
  ∀ M, condition M →
  ∀ bad : A → (b : B) → Fin (n b) → Prop,
    (∀ a ∈ first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k) →
    hits pairs (fun w => Selected s w (fun b k => ¬bad w.1 b k)) ≤ ε.allowance pairs.length

end Verity.Security
