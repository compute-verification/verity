import Proofs.Constructions.Policy.Verifier
import Definitions.InferenceOnly

/-! Policy's statements before their proofs. Each leaves this file as it becomes a theorem. -/

set_option autoImplicit false

namespace Verity.Constructions.Policy

open InferenceOnlyVerifier.Protocol (Params Commitment Evidence)

/-- An accepted case declares a registered circuit, so `SoundStatement` is about something. -/
def DeclaredStatement : Prop :=
  ∀ (p : Params) (c : Commitment) (e : Evidence), accepts p c e = true → ∃ d, Declares p e d

/-- Soundness, error 0: accept at limits the auditor fixed gives Core's relation at the declared division. -/
def SoundStatement : Prop :=
  ∀ (p : Params) (c : Commitment) (e : Evidence) (l : Limits) (d : RegisteredCircuit),
    accepts p c e = true → l.FixedIn p → Declares p e d → (∀ g, d.D.w g ≤ l.width) →
      (statement l d).Holds (division l d)

/-- Completeness: a case the check gives a verdict, whose declared division meets the limits, is accepted. -/
def CompleteStatement : Prop :=
  ∀ (p : Params) (c : Commitment) (e : Evidence) (l : Limits) (d : RegisteredCircuit),
    InferenceOnlyVerifier.Protocol.names p c = true →
    (InferenceOnlyVerifier.Theta.evaluate (InferenceOnlyVerifier.Protocol.instanceOf p e)
      (InferenceOnlyVerifier.Protocol.trustedOf p c)).toBool = true →
    l.FixedIn p → Declares p e d →
    (∀ u, d.D.size (d.𝓘.gates u) ≤ l.gamma ∧
      InferenceOnly.freshInput d (d.𝓘.gates u) * l.den ≤ l.num * d.D.size (d.𝓘.gates u)) →
      accepts p c e = true

end Verity.Constructions.Policy
