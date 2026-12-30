module

/-! Fix the protocol, including its public parameters, and the four sets
    𝓗, 𝒞₊(w), 𝓔 and 𝒞₋ of computations before the interaction. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security
variable {Run C : Type}

/-- The verdict and actual computation from the same run. Only the
    verdict is a protocol output. The analysis classifies the computation. -/
structure Outcome (C : Type) where
  verdict : Option Bool
  actual : C

/-- Bound the joint event b = 1 and a specified failure.
    Verity takes failure to be C ∉ 𝓔. -/
def Sound (one : Run → Prop) (actual : Run → C) (failure : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => one r ∧ failure (actual r))

/-- The same run must both pass and belong to 𝒞₊(w). -/
def Useful (run : Run → Outcome C) (permitted : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => ¬ ((run r).verdict = some true ∧ permitted (run r).actual))

/-- One efficiently samplable distribution per auditor, including malicious
    auditors. It must match every supported view, including visible failures. -/
def Private {Auditor X View : Type} {Dist : Type → Type}
    (real : Auditor → X → Dist View) (supported : X → Prop)
    (efficient : Dist View → Prop) (close : Dist View → Dist View → Prop) :=
  ∀ a, ∃ sim : Dist View, efficient sim ∧
    ∀ x, supported x → close (real a x) sim

/-- Membership in 𝓔 can be tested given the actual computation.
    The verifier may establish it indirectly through the protocol relations. -/
def EfficientlyDecidable (target : C → Prop) (efficient : (C → Bool) → Prop) :=
  ∃ test, efficient test ∧ ∀ c, test c = true ↔ target c

/-- P and all of z are fixed before drawing r. The interaction determines
    both b and C. Use the same honest implementation for usefulness and
    privacy. The simulator receives neither w nor z. -/
def Secure {Workload Input : Type} {Prover : Type _}
    (feasible : C → Prop) (permitted : Workload → C → Prop) (target prohibited : C → Prop)
    (efficientTest : (C → Bool) → Prop) (supported : Workload → Input → Prop)
    (run : Prover → Input → Run → Outcome C) (implements : Workload → Prover → Prop)
    (withinδ withinη : (Run → Prop) → Prop)
    {Auditor View : Type} {Dist : Type → Type}
    (real : Auditor → Prover → Input → Dist View)
    (efficient : Dist View → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  let fits := fun P z => ∀ r, feasible (run P z r).actual
  EfficientlyDecidable target efficientTest ∧
  (∀ w c, feasible c → permitted w c → target c) ∧
  (∀ c, feasible c → target c → ¬prohibited c) ∧
  (∀ P z, fits P z →
    Sound (fun r => (run P z r).verdict = some true) (fun r => (run P z r).actual)
      (fun c => ¬target c) withinδ) ∧
  ∃ honest : Workload → Prover,
    (∀ w, implements w (honest w) ∧ ∀ z, supported w z →
      fits (honest w) z ∧ Useful (run (honest w) z) (permitted w) withinη) ∧
    Private (fun a (s : Workload × Input) => real a (honest s.1) s.2)
      (fun s => supported s.1 s.2) efficient close

end Verity.Security
