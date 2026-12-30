module

public import Proofs.Constructions.Policy.Sound

/-!
# A complying program is accepted

`complete`: where the run's record names the Program and the check of record gives the case a verdict (both decidable),
a declared circuit whose division meets the limits is accepted. The verdict premise is what the deployed check asks of
a case's form: it refuses some that the gate-by-gate reference takes (`InferenceOnlyVerifier.Desc`, "Refusals").
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.Policy

open InferenceOnlyVerifier.Protocol (Params Commitment Evidence instanceOf trustedOf names)
open InferenceOnlyVerifier.Properties

variable {p : Params} {c : Commitment} {e : Evidence} {l : Limits} {d : RegisteredCircuit}

/-- **The case is in the form the deployed check reads**: the record names the Program, and the check gives a verdict,
for or against. Decidable. -/
def Formed (p : Params) (c : Commitment) (e : Evidence) : Prop :=
  names p c = true ∧ (InferenceOnlyVerifier.Theta.evaluate (instanceOf p e) (trustedOf p c)).toBool = true

instance instDecidableFormed : Decidable (Formed p c e) := inferInstanceAs (Decidable (_ ∧ _))

/-- **Completeness**: a formed case whose declared division meets the auditor's limits is accepted. -/
theorem complete (formed : Formed p c e) (fixed : l.FixedIn p) (decl : Declares p e d) (h : Complies l d) :
    accepts p c e = true := by
  obtain ⟨named, verdict⟩ := formed
  obtain ⟨P, j, i, hx, hi, hP, hL, hN, hD⟩ := decl
  cases ev : InferenceOnlyVerifier.Theta.evaluate (instanceOf p e) (trustedOf p c) with
  | error => simp [ev, Except.toBool] at verdict
  | ok out =>
    have reported := (SecurityProofs.DescReports _ _ (SecurityProofs.ThetaSteps.evaluate_ok _ _ _ ev).1).2
      j hx i P d hi hP hL hN hD
    have yes := reported.2.2.1.2 ((complies_iff hx hi fixed).2.2 h)
    simp [accepts, accepted, InferenceOnlyVerifier.Protocol.check, named, ev, yes]

/-- **The check decides the limits**: on a formed case it accepts exactly when the declared division meets them. -/
theorem accepts_iff (formed : Formed p c e) (fixed : l.FixedIn p) (decl : Declares p e d) :
    accepts p c e = true ↔ Complies l d :=
  ⟨fun ok => complies_of_accepts ok fixed decl, complete formed fixed decl⟩

end Verity.Constructions.Policy
