/-! Fix feasibility 𝓗, permission 𝒞₊ and prohibition 𝒞₋ before interaction.
    Each is a predicate on the same object C. C can also be a whole
    input-indexed family if a claim compares different inputs.
    Enforce all relations together before forgetting the declaration. -/
set_option autoImplicit false
namespace Verity.Security
variable {Run C : Type}

/-- All requirements on a computation use one common explanation. -/
def enforced {Evidence : Type} (requirements : C → Evidence → Prop) (c : C) :=
  ∃ e, requirements c e

/-- Bound the joint event ⟨P,V⟩ = 1 and actual computation in 𝒞₋. -/
def Sound (one : Run → Prop) (actual : Run → C) (prohibited : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => one r ∧ prohibited (actual r))

/-- On a valid request, the same run must both pass and belong to 𝒞₊. -/
def Useful (one : Run → Prop) (actual : Run → C) (permitted : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => ¬ (one r ∧ permitted (actual r)))

/-- One simulator per auditor, across all requests. The authorized
    disclosure includes the verdict and is its only input. -/
def Private {Auditor Request Info View : Type} {Dist : Type → Type} [Bind Dist]
    (real : Auditor → Request → Dist View) (disclose : Auditor → Request → Dist Info)
    (permitted : (Info → Dist View) → Prop) (close : Dist View → Dist View → Prop) :=
  ∀ a, ∃ sim : Info → Dist View, permitted sim ∧
    ∀ x, close (real a x) (disclose a x >>= sim)

/-- A prover is feasible on x if every continuation lies in 𝓗.
    Soundness covers every such program. Choose a single implementation
    per workload for usefulness and privacy on every valid input. -/
def Secure {Workload Prover Input : Type}
    (feasible : C → Prop) (permitted : Workload → C → Prop) (prohibited : C → Prop)
    (valid : Workload → Input → Prop)
    (one : Prover → Input → Run → Prop) (actual : Prover → Input → Run → C)
    (implements : Workload → Prover → Prop)
    (withinδ withinη : (Run → Prop) → Prop)
    {Auditor Info View : Type} {Dist : Type → Type} [Bind Dist]
    (real : (Workload → Prover) → Auditor → ((w : Workload) × {x // valid w x}) → Dist View)
    (disclose : (Workload → Prover) → Auditor → ((w : Workload) × {x // valid w x}) → Dist Info)
    (efficient : (Info → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  (∀ w c, permitted w c → ¬ prohibited c) ∧
  (∀ p x, (∀ r, feasible (actual p x r)) → Sound (one p x) (actual p x) prohibited withinδ) ∧
  ∃ honest : Workload → Prover,
    (∀ w, implements w (honest w) ∧ ∀ x, valid w x →
      (∀ r, feasible (actual (honest w) x r)) ∧
      Useful (one (honest w) x) (actual (honest w) x) (permitted w) withinη) ∧
    Private (real honest) (disclose honest) efficient close

end Verity.Security
