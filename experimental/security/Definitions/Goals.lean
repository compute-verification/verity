/-! Fix 𝓗, 𝒞₊(w), 𝓔 and 𝒞₋ on the same type of computations ρ.
    The period theorem uses the unrolled circuit and its evaluated trace.
    A claim about a family must specify a common family for all four sets. -/
set_option autoImplicit false
namespace Verity.Security
variable {Run C : Type}

/-- Bound the joint event ⟨P,V⟩ = 1 and a specified failure.
    Verity takes failure to be ρ ∉ 𝓔. -/
def Sound (one : Run → Prop) (actual : Run → C) (failure : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => one r ∧ failure (actual r))

/-- The same run must both pass and belong to 𝒞₊(w). -/
def Useful (one : Run → Prop) (actual : Run → C) (permitted : C → Prop)
    (within : (Run → Prop) → Prop) :=
  within (fun r => ¬ (one r ∧ permitted (actual r)))

/-- Auditor ranges over efficient, possibly malicious auditors. One simulator
    per auditor must reproduce its full view, including failures, from public inputs. -/
def Private {Auditor Public Secret View : Type} {Dist : Type → Type}
    (real : Auditor → Public → Secret → Dist View) (supported : Public → Secret → Prop)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop) :=
  ∀ a, ∃ sim : Public → Dist View, efficient sim ∧
    ∀ u x, supported u x → close (real a u x) (sim u)

/-- Membership in 𝓔 can be tested given the actual computation.
    The verifier may establish it indirectly through the protocol relations. -/
def EfficientlyDecidable (target : C → Prop) (efficient : (C → Bool) → Prop) :=
  ∃ test, efficient test ∧ ∀ c, test c = true ↔ target c

/-- Soundness covers all feasible provers and inputs. Usefulness and privacy
    concern the same implementation on the supported inputs of each workload.
    Only the first coordinate of an input is public. -/
def Secure {Workload Prover Public Input : Type}
    (feasible : C → Prop) (permitted : Workload → C → Prop) (target prohibited : C → Prop)
    (efficientTest : (C → Bool) → Prop) (supported : Workload → Public × Input → Prop)
    (one : Prover → Public × Input → Run → Prop) (actual : Prover → Public × Input → Run → C)
    (implements : Workload → Prover → Prop)
    (withinδ withinη : (Run → Prop) → Prop)
    {Auditor View : Type} {Dist : Type → Type}
    (real : Auditor → Prover → Public × Input → Dist View)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  EfficientlyDecidable target efficientTest ∧
  (∀ w c, feasible c → permitted w c → target c) ∧
  (∀ c, feasible c → target c → ¬prohibited c) ∧
  (∀ p x, (∀ r, feasible (actual p x r)) →
    Sound (one p x) (actual p x) (fun c => ¬target c) withinδ) ∧
  ∃ honest : Workload → Prover,
    (∀ w, implements w (honest w) ∧ ∀ x, supported w x →
      (∀ r, feasible (actual (honest w) x r)) ∧
      Useful (one (honest w) x) (actual (honest w) x) (permitted w) withinη) ∧
    Private (fun a u (r : Workload × Input) => real a (honest r.1) (u,r.2))
      (fun u r => supported r.1 (u,r.2)) efficient close

end Verity.Security
